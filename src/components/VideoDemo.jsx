import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowUpRight, Download, Play, Scan, Film } from 'lucide-react'
import './video-demo.css'

const scenes = [
  {name:'Highway', base:'traffic', duration:'00:15'},
  {name:'Riders without helmets', base:'city', duration:'00:08'}
]

const clips = [
  { name: 'Detections', file: '-detected.mp4', poster: '-poster.webp', icon: Scan },
  { name: 'Raw video', file: '-raw.mp4', poster: '-raw-poster.webp', icon: Film }
]

export function playDemo(player) {
  // Native controls stay available if the browser requires a second gesture.
  player.play().catch(() => {})
}

export default function VideoDemo({ player }) {
  const [scene, setScene] = useState(() => new URLSearchParams(location.search).get('scene')==='city' ? 1 : 0)
  const [mode, setMode] = useState(0)
  const [started, setStarted] = useState(false)
  const [near, setNear] = useState(false)
  const [error, setError] = useState(false)
  const resume = useRef(null)
  const clip = clips[mode]
  const route = scenes[scene]
  const source = '/' + route.base + clip.file

  useEffect(() => {
    const video = player.current
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) video.pause()
    })
    observer.observe(video)
    const preload = new IntersectionObserver(([entry])=>{
      if (entry.isIntersecting) { setNear(true); preload.disconnect() }
    },{rootMargin:'360px'})
    preload.observe(video)
    const onVisibility = () => { if (document.hidden) video.pause() }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      observer.disconnect()
      preload.disconnect()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [player])

  function switchScene(index) {
    if (scene===index) return
    const video=player.current
    resume.current={time:0,playing:!video.paused && !video.ended}
    setScene(index)
    setError(false)
  }

  function switchClip(index) {
    if (index === mode) return
    const video = player.current
    // A second switch can happen before the next file has loaded its metadata.
    resume.current ??= { time: video.currentTime, playing: !video.paused && !video.ended }
    setMode(index)
    setError(false)
  }

  useLayoutEffect(() => {
    // Wait for React to commit the new source before starting playback.
    if (resume.current?.playing) playDemo(player.current)
  }, [mode, scene, player])

  return <section className="section road" id="video" aria-labelledby="road-title">
    <div className="road-copy">
      <div className="eyebrow mono"><span className="stripes"/>Video demo</div>
      <h2 id="road-title">On the road</h2>
      <p>Choose a road scene. Switch between detections and raw video at the same moment.</p>
      <div className="scenes" role="group" aria-label="Road scene">
        {scenes.map(({name}, i)=><button key={name} aria-pressed={scene===i}
          onClick={()=>switchScene(i)}><span className="mono" aria-hidden="true">0{i+1}</span>{name}</button>)}
      </div>
      <div className="modes" role="group" aria-label="Video view">
        {clips.map(({name, icon: Icon}, i) => <button key={name} aria-pressed={mode === i}
          onClick={() => switchClip(i)}><Icon size={18}/>{name}</button>)}
      </div>
      <div className="road-key">
        <span><i className="dot label-0"/>Helmet</span>
        <span><i className="dot label-1"/>No helmet</span>
      </div>
      <p className="explain" id="road-explain">Each number follows a head. YOLO11s checks the full frame and overlapping close-ups. The tracker combines observations to steady the label and fills brief gaps. Distant riders can still be missed.</p>
      <div className="road-links">
        <a href={source} download>Download {mode ? 'raw' : 'labeled'} MP4 <Download size={16}/></a>
        <a href="#detector">Try your own clip <ArrowUpRight size={17}/></a>
      </div>
    </div>
    <div className="road-media">
      <div className="road-player">
        <video ref={player} src={source} poster={near ? '/'+route.base+clip.poster : undefined} width="960" height="960"
          aria-label={route.name+' · '+clip.name} aria-describedby="road-explain"
          controls={started} playsInline muted preload={started ? 'metadata' : 'none'}
          onPlay={() => setStarted(true)}
          onLoadedMetadata={event => {
            if (resume.current) event.currentTarget.currentTime = resume.current.time
            resume.current = null
          }}
          onError={() => setError(true)}/>
        {!started && !error && <button aria-label="Play traffic demo" onClick={() => playDemo(player.current)}>
          <Play fill="currentColor" size={28}/>
        </button>}
      </div>
      {error && <p role="alert">This browser could not play the clip. Use the MP4 download to watch it.</p>}
      <div className="road-meta mono"><span>0{scene+1} / {clip.name}</span><span>{route.duration} &nbsp;·&nbsp; 30 FPS</span></div>
    </div>
  </section>
}
