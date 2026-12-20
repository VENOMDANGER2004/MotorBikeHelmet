import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { ArrowUpRight, Download, Play, Scan, Film } from 'lucide-react'
import './video-demo.css'

const clips = [
  { name: 'Detections', file: '/traffic-detected.mp4', poster: '/traffic-poster.webp', icon: Scan },
  { name: 'Raw video', file: '/traffic-raw.mp4', poster: '/traffic-raw-poster.webp', icon: Film }
]

export function playDemo(player) {
  // Native controls stay available if the browser requires a second gesture.
  player.play().catch(() => {})
}

export default function VideoDemo({ player }) {
  const [mode, setMode] = useState(0)
  const [started, setStarted] = useState(false)
  const [error, setError] = useState(false)
  const resume = useRef(null)
  const clip = clips[mode]

  useEffect(() => {
    const video = player.current
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) video.pause()
    })
    observer.observe(video)
    const onVisibility = () => { if (document.hidden) video.pause() }
    document.addEventListener('visibilitychange', onVisibility)
    return () => {
      observer.disconnect()
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [player])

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
  }, [mode, player])

  return <section className="section road" id="video" aria-labelledby="road-title">
    <div className="road-copy">
      <div className="eyebrow mono"><span className="stripes"/>Video demo</div>
      <h2 id="road-title">On the road</h2>
      <p>Follow riders through 15 seconds of traffic. Switch to the raw video at any point to check what the detector saw.</p>
      <div className="modes" role="group" aria-label="Video view">
        {clips.map(({name, icon: Icon}, i) => <button key={name} aria-pressed={mode === i}
          onClick={() => switchClip(i)}><Icon size={18}/>{name}</button>)}
      </div>
      <div className="road-key">
        <span><i className="dot label-0"/>Helmet</span>
        <span><i className="dot label-1"/>No helmet</span>
      </div>
      <p className="explain" id="road-explain">YOLO11s checked all 450 frames in advance. The boxes show its predictions and confidence scores. Look for missed riders and false alarms.</p>
      <div className="road-links">
        <a href={clip.file} download>Download {mode ? 'raw' : 'labeled'} MP4 <Download size={16}/></a>
        <a href="#detector">Try your own clip <ArrowUpRight size={17}/></a>
      </div>
    </div>
    <div className="road-media">
      <div className="road-player">
        <video ref={player} src={clip.file} poster={clip.poster} width="960" height="960"
          aria-label={'Traffic demo · ' + clip.name} aria-describedby="road-explain"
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
      <div className="road-meta mono"><span>01 / {clip.name}</span><span>00:15 &nbsp;·&nbsp; 30 FPS</span></div>
    </div>
  </section>
}
