import { useCallback, useEffect, useRef, useState } from 'react'
import { useReducedMotion, useScroll, useTransform } from 'motion/react'
import * as motion from 'motion/react-m'
import { Pause, Play } from 'lucide-react'
import './rider-scan.css'

// Keep SWEEP in step with the --scan transition in rider-scan.css.
const SWEEP = 1800
const HOLD = { first: 1500, helmet: 3000, bare: 3800 }
const ease = [0.22, 1, 0.36, 1]
const sizes = '(max-width: 760px) 92vw, 55vw'
const sources = name => ({ src: `/${name}.webp`, srcSet: `/${name}-small.webp 800w, /${name}.webp 1254w`, sizes })

/** State for the cover illustration: which rider is showing and whether the beam is moving. */
export function useRiderScan() {
  const reduced = useReducedMotion()
  const host = useRef(null)
  const started = useRef(false)
  const [bare, setBare] = useState(false)
  const [scanning, setScanning] = useState(false)
  const [auto, setAuto] = useState(true)
  const [ready, setReady] = useState(false)
  const [visible, setVisible] = useState(false)

  const sweep = useCallback(next => {
    setBare(next)
    setScanning(!reduced)
  }, [reduced])

  // Hold the loop while the cover is off screen or the tab is hidden.
  useEffect(() => {
    let inView = false
    const update = () => setVisible(inView && !document.hidden)
    const observer = new IntersectionObserver(([entry]) => { inView = entry.isIntersecting; update() }, { threshold: 0.3 })
    observer.observe(host.current)
    document.addEventListener('visibilitychange', update)
    return () => { observer.disconnect(); document.removeEventListener('visibilitychange', update) }
  }, [])

  // Restarts when the direction flips halfway through a sweep.
  useEffect(() => {
    if (!scanning) return
    const timer = setTimeout(() => setScanning(false), SWEEP)
    return () => clearTimeout(timer)
  }, [scanning, bare])

  useEffect(() => {
    if (!auto || reduced || !ready || !visible || scanning) return
    const wait = !started.current ? HOLD.first : bare ? HOLD.bare : HOLD.helmet
    const timer = setTimeout(() => { started.current = true; sweep(!bare) }, wait)
    return () => clearTimeout(timer)
  }, [auto, reduced, ready, visible, scanning, bare, sweep])

  return {
    host, reduced, bare, scanning, ready, playing: auto && !reduced,
    onReady: useCallback(() => setReady(true), []),
    choose(next) { setAuto(false); if (next !== bare) sweep(next) },
    toggle() { setAuto(value => !value) }
  }
}

export function RiderScan({ scan, section }) {
  const { host, reduced, bare, scanning, onReady } = scan
  const second = useRef(null)
  const status = scanning ? 'Scanning' : bare ? 'No helmet' : 'Helmet detected'
  const { scrollYProgress } = useScroll({ target: section, offset: ['start start', 'end start'] })
  const y = useTransform(scrollYProgress, [0, 1], ['0%', '15%'])

  // Never sweep to a picture that has not been decoded yet.
  useEffect(() => {
    let current = true
    second.current.decode().then(() => { if (current) onReady() }).catch(() => {})
    return () => { current = false }
  }, [onReady])

  return <motion.div className="portrait" ref={host} role="img" style={reduced ? {} : { y }}
    aria-label={'Illustration: motorcycle rider ' + (bare ? 'without a helmet' : 'wearing a full-face helmet')}
    data-rider={bare ? 'bare' : 'helmet'} data-scanning={scanning || undefined}
    initial={reduced ? false : { clipPath: 'inset(0 0 0 26%)' }}
    animate={{ clipPath: 'inset(0 0 0 0%)' }} transition={{ duration: 0.48, ease }}>
    <div className="rider-frame">
      <img {...sources('rider')} width="1254" height="1254" alt="" fetchPriority="high"/>
      <img {...sources('rider-bare')} width="1254" height="1254" alt="" className="bare" ref={second}
        decoding="async" fetchPriority="low"/>
      <i className="beam"/>
    </div>
    <div className="reticle"><i/><i/><i/><i/></div>
    <div className="leader">
      <svg viewBox="0 0 175 72" fill="none" stroke="currentColor" preserveAspectRatio="none">
        <path d="M 0 71 L 71 1 H 175" vectorEffect="non-scaling-stroke"/>
      </svg>
      <b/>
      <span className="tag mono"><em/>
        <span className="state" key={status}>{status}</span>
      </span>
    </div>
  </motion.div>
}

export function RiderControls({ scan }) {
  const { bare, ready, reduced, playing, choose, toggle } = scan
  return <div className="rider-switch mono" role="group" aria-label="Cover illustration">
    {!reduced && <button className="loop" aria-label={playing ? 'Pause scan' : 'Play scan'} onClick={toggle}>
      {playing ? <Pause size={15} fill="currentColor"/> : <Play size={15} fill="currentColor"/>}
    </button>}
    <button aria-pressed={!bare} onClick={() => choose(false)}>Helmet</button>
    <button aria-pressed={bare} disabled={!ready} onClick={() => choose(true)}>No helmet</button>
  </div>
}
