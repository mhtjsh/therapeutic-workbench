"""OptimusKG parquet -> neo4j-admin bulk-import CSVs (+ entity index for the linker).

Design:
  * node labels are readable (Drug, Gene, Disease, ...); one global :ID space (ids are globally unique)
  * relationship TYPE = file pair (DRUG_GENE, DRUG_DISEASE, ...); the fine-grained OptimusKG `relation`
    (INHIBITOR, INDICATION, ...) is the `relation` property
  * bulky/unused blobs are dropped; every node gets `name` (gene: symbol) and `synonyms` (flat string list)
Usage: 03_build_import.py <optimuskg_dir> <out_dir>
"""
import glob, json, os, sys
import polars as pl

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

LABELS = {"anatomy": "Anatomy", "biological_process": "BiologicalProcess", "cellular_component": "CellularComponent",
          "disease": "Disease", "drug": "Drug", "exposure": "Exposure", "gene": "Gene",
          "molecular_function": "MolecularFunction", "pathway": "Pathway", "phenotype": "Phenotype"}

DROP = {
    "drug": {"mol_file_base64", "mol_image_base64", "struct_id", "cd_id", "rgb", "enhanced_stereo", "aromatic_carbons",
             "sp3_count", "sp2_count", "sp_count", "halogen_count", "hetero_sp2_count", "rotatable_bonds", "o_n",
             "oh_nh", "inchi", "mrdef", "alogs", "number_of_formulations", "accession_numbers", "source_ids"},
    "gene": {"transcript_ids", "canonical_exons", "alternative_genes", "hallmarks_attributes", "cancer_hallmarks",
             "constraint_scores", "homologues", "tractability", "chemical_probes", "canonical_transcript",
             "transcription_start_site", "target_enabling_package", "obsolete_symbols", "obsolete_names",
             "subcellular_locations", "safety_liabilities", "target_class", "associated_proteins", "xrefs",
             "genomic_location", "symbol_synonyms", "name_synonyms"},
}


def fmt_type(dt):
    if dt == pl.Boolean: return "boolean"
    if dt.is_integer(): return "long"
    if dt.is_float(): return "double"
    if dt == pl.String: return "string"
    if isinstance(dt, pl.List): return fmt_type(dt.inner) + "[]"
    raise ValueError(dt)


def finalize(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Cast list cols to ';'-joined strings, build neo4j-admin header names."""
    cols, hdr = [], []
    for c, dt in df.schema.items():
        t = fmt_type(dt)
        if t.endswith("[]"):
            e = pl.col(c).list.eval(pl.element().cast(pl.String).str.replace_all(";", ","))
            cols.append(e.list.join(";").alias(c))
        else:
            cols.append(pl.col(c))
        hdr.append(f"{c}:{t}")
    return df.select(cols), hdr


def write_csv(df, hdr, path):
    # header written manually so we control the neo4j-admin type annotations
    with open(path, "wb") as fh:
        fh.write((",".join(hdr) + "\n").encode())
        df.write_csv(fh, include_header=False)


def lst_labels(col, field="label"):
    return pl.col(col).list.eval(pl.element().struct.field(field)).alias(col)


def flatten_props(df: pl.DataFrame, drop: set[str]) -> pl.DataFrame:
    df = df.unnest("properties")
    for c in [c for c, d in df.schema.items() if isinstance(d, pl.Struct)]:
        if c in drop:
            df = df.drop(c); continue
        df = df.unnest(c) if c == "sources" else df.drop(c)  # only `sources` structs are kept (as sources_*)
    ren = {"direct": "sources_direct", "indirect": "sources_indirect"}
    return df.rename({k: v for k, v in ren.items() if k in df.columns})


def build_nodes():
    index_rows = []
    for key, lab in LABELS.items():
        df = pl.read_parquet(f"{SRC}/nodes/{key}.parquet")
        drop = DROP.get(key, set())
        props = df["properties"]
        # ---- pull alias material before flattening
        if key == "gene":
            g = df.unnest("properties")
            syn = g.select(
                pl.concat_list(
                    [pl.col(c).list.eval(pl.element().struct.field("label")) for c in ("synonyms", "symbol_synonyms", "name_synonyms")]
                ).list.unique().alias("syn"),
                pl.col("xrefs").list.eval(pl.element().struct.field("id")).alias("xr"),
                pl.col("target_class").list.eval(pl.element().struct.field("label")).alias("tc"),
                pl.col("safety_liabilities").list.eval(pl.element().struct.field("event")).list.unique().alias("sf"),
                pl.col("subcellular_locations").list.eval(pl.element().struct.field("location")).list.unique().alias("sl"),
            )
            df = df.with_columns(pl.Series("_syn", syn["syn"]), pl.Series("_xr", syn["xr"]),
                                 pl.Series("_tc", syn["tc"]), pl.Series("_sf", syn["sf"]), pl.Series("_sl", syn["sl"]))
        flat = flatten_props(df, drop)
        flat = flat.drop([c for c in flat.columns if c in drop])
        if key == "gene":
            flat = flat.with_columns(
                pl.col("name").alias("full_name"),
                pl.col("symbol").alias("name"),
                pl.col("_syn").alias("synonyms"), pl.col("_tc").alias("target_classes"),
                pl.col("_sf").alias("safety_events"), pl.col("_sl").alias("subcellular_locations"),
            ).drop(["symbol", "_syn", "_xr", "_tc", "_sf", "_sl"])
            xr = df["_xr"]
        elif key == "disease":
            flat = flat.with_columns(
                pl.concat_list("exact_synonyms", "related_synonyms", "narrow_synonyms", "broad_synonyms").list.unique().alias("synonyms")
            ).drop(["obsolete_terms", "obsolete_xrefs", "concept_ids", "snomed_concept_ids", "concept_names"], strict=False)
            xr = None
        elif key == "phenotype":
            flat = flat.with_columns(
                pl.concat_list("exact_synonyms", "related_synonyms", "narrow_synonyms", "broad_synonyms").list.unique().alias("synonyms")
            ).drop(["obsolete_terms", "obsolete_xrefs", "concept_ids", "snomed_concept_ids", "concept_names"], strict=False)
            xr = None
        elif key == "drug":
            xr = None
        else:
            xr = None
        if "synonyms" not in flat.columns:
            flat = flat.with_columns(pl.lit(None, dtype=pl.List(pl.String)).alias("synonyms"))
        # ---- entity index rows (for linker)
        cols = ["id", "name", "synonyms"] + [c for c in ("trade_names",) if c in flat.columns]
        ix = flat.select([c for c in cols if c in flat.columns])
        al = [pl.col("synonyms").fill_null([])]
        if "trade_names" in ix.columns: al.append(pl.col("trade_names").fill_null([]))
        if "full_name" in flat.columns:
            ix = ix.with_columns(flat["full_name"].alias("full_name")); al.append(pl.col("full_name").map_elements(lambda x: [x] if x else [], return_dtype=pl.List(pl.String)))
        ix = ix.with_columns(pl.concat_list(al).alias("aliases")).select("id", "name", "aliases").with_columns(pl.lit(lab).alias("type"))
        index_rows.append(ix)
        # ---- CSV
        flat = flat.drop([c for c in ("label",) if c in flat.columns])
        flat = flat.select(["id"] + [c for c in flat.columns if c != "id"])
        body = flat
        body, hdr = finalize(body)
        hdr[0] = "id:ID"
        body = body.with_columns(pl.lit(lab).alias(":LABEL"))
        hdr.append(":LABEL")
        write_csv(body, hdr, f"{OUT}/node_{key}.csv")
        print("nodes", key, body.shape, flush=True)
    idx = pl.concat(index_rows)
    idx.write_parquet(f"{OUT}/entity_index.parquet")
    print("entity_index", idx.shape)


def build_edges():
    keys = sorted(LABELS, key=len, reverse=True)
    node_ids = {k: set(pl.read_parquet(f"{SRC}/nodes/{k}.parquet", columns=["id"])["id"]) for k in LABELS}
    for f in sorted(glob.glob(f"{SRC}/edges/*.parquet")):
        b = os.path.basename(f)[:-8]
        s = next(k for k in keys if b.startswith(k + "_")); e = b[len(s) + 1:]
        df = pl.read_parquet(f)
        before = len(df)
        df = df.filter(pl.col("from").is_in(list(node_ids[s])) & pl.col("to").is_in(list(node_ids[e])))
        if len(df) != before: print(f"  {b}: dropped {before-len(df)} dangling edges")
        df = df.unnest("properties")
        if "relation_assertions" in df.columns:
            df = df.with_columns(pl.col("relation_assertions").list.eval(
                pl.element().struct.field("source") + ":" + pl.element().struct.field("relation")).alias("assertions"))
            df = df.drop("relation_assertions")
        if "sources" in df.columns:
            df = df.unnest("sources").rename({"direct": "sources_direct", "indirect": "sources_indirect"})
        df = df.rename({"label": "code"})
        df = df.drop([c for c in ("source_ids", "source_urls", "year_initial", "year_final", "structure_id", "drug_disease_id", "bio_curation") if c in df.columns])
        df = df.rename({"from": ":START_ID", "to": ":END_ID"}).with_columns(pl.lit(b.upper()).alias(":TYPE"))
        body = df.drop([":START_ID", ":END_ID", ":TYPE"])
        body, hdr = finalize(body)
        body = pl.concat([df.select(":START_ID", ":END_ID", ":TYPE"), body], how="horizontal")
        write_csv(body, [":START_ID", ":END_ID", ":TYPE"] + hdr, f"{OUT}/edge_{b}.csv")
        print("edges", b, body.shape, flush=True)


if __name__ == "__main__":
    build_nodes()
    build_edges()
    print("done")
