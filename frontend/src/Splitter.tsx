import { useEffect, useRef, useState } from 'react'

/** drag-to-resize divider; widths persist in localStorage */
export function usePanes(key: string, init: [number, number]) {
  const [w, setW] = useState<[number, number]>(() => {
    try {
      const s = JSON.parse(localStorage.getItem(key) || '')
      if (Array.isArray(s) && s.length === 2) return [Number(s[0]), Number(s[1])] as [number, number]
    } catch {}
    return init
  })
  useEffect(() => { localStorage.setItem(key, JSON.stringify(w)) }, [key, w])
  return [w, setW] as const
}

export function Splitter({ onDrag, onReset }: { onDrag: (dx: number) => void; onReset?: () => void }) {
  const last = useRef(0); const [live, setLive] = useState(false)
  const down = (e: React.MouseEvent) => {
    e.preventDefault(); last.current = e.clientX; setLive(true)
    const move = (ev: MouseEvent) => { onDrag(ev.clientX - last.current); last.current = ev.clientX }
    const up = () => { setLive(false); window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up) }
    window.addEventListener('mousemove', move); window.addEventListener('mouseup', up)
  }
  const key = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); onDrag(e.shiftKey ? -64 : -16) }
    else if (e.key === 'ArrowRight') { e.preventDefault(); onDrag(e.shiftKey ? 64 : 16) }
    else if (e.key === 'Home' || e.key === 'Enter') { e.preventDefault(); onReset?.() }
  }
  return <div className={'splitter' + (live ? ' live' : '')} role="separator" aria-orientation="vertical" aria-label="resize panel" tabIndex={0}
              onMouseDown={down} onDoubleClick={onReset} onKeyDown={key} title="drag to resize · arrow keys nudge · double-click to reset" />
}
