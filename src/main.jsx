import { createRoot } from 'react-dom/client'
import { useEffect, useLayoutEffect, useState, useRef, lazy, Suspense } from 'react'
import { motion, MotionConfig, useReducedMotion, useScroll, useTransform } from 'motion/react'
import Lenis from 'lenis'
import { ArrowUpRight, ArrowDown, ArrowUp, Github, Menu, X, Play, Box, Plus, Minus } from 'lucide-react'
import Magnet from './components/Magnet'
import Detector from './components/Detector'
import VideoDemo, { playDemo } from './components/VideoDemo'
import '@fontsource/anton/latin-400.css'
import '@fontsource/ibm-plex-mono/latin-500.css'
import 'lenis/dist/lenis.css'
import './style.css'

const Helmet = lazy(() => import('./components/Helmet'))
const repo = 'https://github.com/VENOMDANGER2004/MotorBikeHelmet'
const sections = [['overview', 'Overview'], ['detector', 'Detector'], ['video', 'Video demo'], ['how', 'How it works']]
const ease = [0.22, 1, 0.36, 1]

function Logo() {
  return <a className="logo" href="#overview"><img src="/mark.svg" alt=""/>EdgeTrack</a>
}

function Header() {
  const [open, setOpen] = useState(false)
  const [active, setActive] = useState('overview')
  useEffect(() => {
    const observer = new IntersectionObserver(entries => {
      for (const item of entries) if (item.isIntersecting) setActive(item.target.id)
    }, { rootMargin: '-32% 0px -62% 0px' })
    sections.forEach(([id]) => observer.observe(document.getElementById(id)))
    const escape = event => { if (event.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', escape)
    return () => { observer.disconnect(); window.removeEventListener('keydown', escape) }
  }, [])
  return <header onClick={event => event.target.closest('a') && setOpen(false)}>
    <Logo/>
    <nav id="navigation" className={open ? 'open' : ''}>
      {sections.map(([id, label]) => <a key={id} href={'#' + id}
        aria-current={id === active ? 'location' : undefined}>{label}</a>)}
    </nav>
    <a className="github pill" href={repo} target="_blank" rel="noreferrer">
      <Github size={18}/>GitHub<ArrowUpRight size={17}/>
    </a>
    <button className="menu" aria-expanded={open} aria-controls="navigation"
      aria-label={open ? 'Close menu' : 'Open menu'} onClick={() => setOpen(!open)}>
      {open ? <X/> : <Menu/>}
    </button>
  </header>
}

function Hero({ runDemo }) {
  const section = useRef(null)
  const reduced = useReducedMotion()
  const { scrollYProgress } = useScroll({ target: section, offset: ['start start', 'end start'] })
  const y = useTransform(scrollYProgress, [0, 1], ['0%', '15%'])
  const scan = useTransform(scrollYProgress, [0.01, 0.65], ['0%', '110%'])
  return <section id="overview" ref={section} className="hero">
    <Header/>
    <div className="hero-body">
      <motion.div className="portrait" aria-hidden="true" style={reduced ? {} : { y }}
        initial={reduced ? false : { clipPath: 'inset(0 0 0 100%)' }}
        animate={{ clipPath: 'inset(0 0 0 0%)' }} transition={{ duration: 0.85, ease }}>
        <img src="/rider.webp" width="1254" height="1254" alt="" fetchPriority="high"/>
        {!reduced && <motion.div className="scan" style={{ '--scan': scan }}><img src="/rider.webp" alt=""/></motion.div>}
        <div className="reticle">
          <i/><i/><i/><i/>
          <div className="leader">
            <svg viewBox="0 0 175 72" fill="none" stroke="currentColor" preserveAspectRatio="none">
              <path d="M 0 71 L 71 1 H 175" vectorEffect="non-scaling-stroke"/>
            </svg>
            <b/>
            <span className="tag mono"><em/>Helmet detected</span>
          </div>
        </div>
      </motion.div>
      <div className="hero-copy">
        <div className="eyebrow mono"><span className="stripes"/>Motorcycle safety AI</div>
        <h1>{['Helmet', 'Detection'].map((word, i) => <span className="line" key={word}>
          <motion.span initial={reduced ? false : {y:'105%'}} animate={{y:0}}
            transition={{duration:0.75, ease, delay:i*0.08}}>{word}</motion.span>
        </span>)}</h1>
        <p>Check riders for helmets in photos, videos and live camera feeds. Right in your browser.</p>
        <div className="actions">
          <Magnet padding={26} magnetStrength={5} maxOffset={7} disabled={reduced}>
            <a href="#detector" className="pill primary">Launch detector <ArrowUpRight size={21}/></a>
          </Magnet>
          <a className="demo" href="#video" onClick={runDemo}>
            <span className="circle"><Play size={14} fill="currentColor"/></span>Watch demo
          </a>
        </div>
      </div>
      <div className="hero-base">
        <a className="scroll mono" href="#detector"><span className="circle"><ArrowDown size={17}/></span> Scroll to explore</a>
        <a className="view-link mono" href="#how"><Box size={21}/> 3D view <ArrowUpRight size={16}/></a>
      </div>
    </div>
  </section>
}

const steps = [
  ['Find the head', 'YOLO11s locates heads with and without helmets. YOLOv8n adds a second set of boxes on still images. The image is resized with padding so the rider keeps the same proportions.'],
  ['Check the mirror', 'For photos, the model also checks a flipped copy. EdgeTrack maps both sets of boxes back onto the original image and matches overlapping predictions.'],
  ['Review the result', 'A fine-tuned YOLO26 model checks each photo crop. Conflicts and weak detections get a review flag. Video files use a trained tracker to link heads between frames. Live cameras use YOLO11s. Freeze a frame to run the full two-view check.']
]

function Method() {
  const [active, setActive] = useState(0)
  const target = useRef(null)
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { setVisible(true); observer.disconnect() }
    }, { rootMargin: '350px' })
    observer.observe(target.current)
    return () => observer.disconnect()
  }, [])
  return <section className="method section" ref={target} id="how">
    <div>
      <div className="eyebrow mono"><span className="stripes"/>Under the hood</div>
      <h2>How it works</h2>
      {steps.map(([name, text], i) => <div key={name} className="step">
        <h3><button aria-label={name} onClick={() => setActive(active === i ? null : i)} aria-expanded={active === i}>
          <span className="mono">0{i+1}</span>{name}{active === i ? <Minus/> : <Plus/>}
        </button></h3>
        {i === active && <motion.p initial={{ opacity:0 }} animate={{ opacity:1 }}>{text}</motion.p>}
      </div>)}
    </div>
    <div className="model">
      {visible && <Suspense fallback={<span className="mono">Loading 3D view…</span>}><Helmet step={active}/></Suspense>}
    </div>
  </section>
}

function App() {
  const reduced = useReducedMotion()
  const player = useRef(null)
  useLayoutEffect(() => {
    // Section links have to wait for React to mount their targets.
    const target = document.getElementById(window.location.hash.slice(1))
    if (target) target.scrollIntoView()
    else window.scrollTo(0, 0)
  }, [])
  useEffect(() => {
    if (reduced) return
    const scroll = new Lenis({ autoRaf: true, lerp: 0.14, anchors: true, stopInertiaOnNavigate: true })
    return () => scroll.destroy()
  }, [reduced])
  return <MotionConfig reducedMotion="user">
    <main>
      <Hero runDemo={() => playDemo(player.current)}/>
      <Detector/>
      <VideoDemo player={player}/>
      <Method/>
    </main>
    <footer><Logo/><a href={repo} target="_blank" rel="noreferrer">View source <ArrowUpRight size={16}/></a>
      <a href="#overview">Back to top <ArrowUp size={16}/></a></footer>
  </MotionConfig>
}

createRoot(document.getElementById('root')).render(<App/>)
