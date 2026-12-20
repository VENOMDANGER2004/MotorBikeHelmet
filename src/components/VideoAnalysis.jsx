import { useEffect, useRef, useState } from 'react'
import { Download, Pause, Play, RotateCcw, ArrowLeft, ArrowRight } from 'lucide-react'
import { names } from '../detection'
import { boxesAt, stabilize, videoCandidates } from '../videoTracks'
import { frameReader, regions, place, unpackReplay } from '../videoFrames'

const uploadFps = 3
const mediaError = 'This video could not be decoded. Try an H.264 MP4 file or a WebM file supported by this browser.'
const modelError = 'The detector could not start. Check your connection and available memory, or try the included clip.'

// Resolve once per seek. Some mobile decoders fire loadeddata and canplay
// together, or skip loadeddata entirely when data saving is enabled.
function waitFor(player, events, signal, message) {
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>finish(Error(message)),30000)
    const ready=()=>finish()
    const failed=()=>finish(Error(mediaError))
    const aborted=()=>finish(Error('Cancelled'))
    function finish(error) {
      clearTimeout(timer)
      events.forEach(e=>player.removeEventListener(e,ready))
      player.removeEventListener('error',failed)
      signal.removeEventListener('abort',aborted)
      if (error) reject(error)
      else resolve()
    }
    events.forEach(e=>player.addEventListener(e,ready))
    player.addEventListener('error',failed)
    signal.addEventListener('abort',aborted)
  })
}

async function seekTo(player,time,signal) {
  if (Math.abs(player.currentTime-time)<.0001 && player.readyState>=2 && !player.seeking) return
  const ready=waitFor(player,['seeked'],signal,'Seeking stalled. Try a shorter MP4 clip.')
  player.currentTime=time
  await ready
}

async function analyzeUpload(player,detailed,signal,onProgress) {
  const width=player.videoWidth, height=player.videoHeight
  const areas=regions(width,height,detailed)
  const read=frameReader()
  const history=[]
  let worker, modelName='11s', id=0
  function run(region) {
    const {pixels,shape}=read(player,region)
    worker ??= new Worker(new URL('../inference.worker.js',import.meta.url),{type:'module'})
    return new Promise((resolve,reject)=>{
      const job=++id
      const timer=setTimeout(()=>finish(null,modelError),90000)
      const abort=()=>finish(null,'Cancelled')
      function finish(rows,error) {
        clearTimeout(timer)
        signal.removeEventListener('abort',abort)
        worker.onerror=worker.onmessage=null
        if (error) reject(Error(error))
        else resolve(rows)
      }
      signal.addEventListener('abort',abort)
      worker.onerror=()=>finish(null,modelError)
      worker.onmessage=({data})=>{
        if (data.id!==job) return
        if (data.progress) return onProgress(data.progress,history.length,count)
        if (data.error) return finish(null,modelError)
        finish(data.detections)
      }
      try { worker.postMessage({id:job,modelName,pixels,shape},[pixels.buffer]) }
      catch { finish(null,modelError) }
    })
  }
  // WebM recordings can have an unknown duration until a seek reaches EOF.
  if (!Number.isFinite(player.duration)) {
    await seekTo(player,1e9,signal)
    await seekTo(player,0,signal)
  }
  if (!Number.isFinite(player.duration) || !player.duration || !width || !height) throw Error(mediaError)
  const count=Math.max(1,Math.ceil(player.duration*uploadFps-.01))
  try {
    for (let i=0; i<count; i++) {
      signal.throwIfAborted()
      const time=i/uploadFps
      await seekTo(player,time,signal)
      const groups=[]
      for (const [j,region] of areas.entries()) {
        signal.throwIfAborted()
        onProgress(areas.length>1 ? 'Checking view '+(j+1)+' of 5…' : 'Checking video…',i,count)
        let rows
        try { rows=await run(region) }
        catch (e) {
          if (signal.aborted || modelName==='8n' || e.message!==modelError) throw e
          worker?.terminate()
          worker=null
          modelName='8n'
          rows=await run(region)
        }
        groups.push(place(rows,region,j>0))
      }
      history.push({time,detections:videoCandidates(groups),modelName})
    }
    await seekTo(player,0,signal)
    return {samples:stabilize(history,uploadFps),modelName:[...new Set(history.map(f=>f.modelName))].join(' + YOLO')}
  } finally { worker?.terminate() }
}

export default function VideoAnalysis({file,detailed,onExit}) {
  const video=useRef(null)
  const demo=typeof file==='string'
  const fps=demo ? 30 : uploadFps
  const [frames,setFrames]=useState([])
  const [time,setTime]=useState(0)
  const [size,setSize]=useState([3,2])
  const [error,setError]=useState('')
  const [replay,setReplay]=useState(false)
  const [model,setModel]=useState('11s')
  const [progress,setProgress]=useState({message:'Opening clip…',done:0,total:0})
  const [attempt,setAttempt]=useState(0)
  const [width,height]=size
  const index=Math.max(0,Math.min(frames.length-1,Math.floor(time*fps+.0001)))
  const finished=frames.length>0 && !error
  const shown=finished ? boxesAt(frames,index,time) : []

  useEffect(()=>{
    const player=video.current
    const controller=new AbortController()
    const {signal}=controller
    const url=demo ? '/'+file+'-raw.mp4' : URL.createObjectURL(file)
    const progress=(message,done,total)=>setProgress({message,done,total})
    async function start() {
      setError('')
      setFrames([])
      setTime(0)
      progress('Opening clip…',0,0)
      const ready=waitFor(player,demo ? ['loadedmetadata'] : ['loadeddata','canplay'],signal,mediaError)
      player.src=url
      player.load()
      await ready
      signal.throwIfAborted()
      setSize([player.videoWidth,player.videoHeight])
      if (demo) {
        progress('Loading saved detections…',0,0)
        try {
          const response=await fetch('/'+file+'-tracks.json',{signal})
          if (!response.ok) throw Error()
          const samples=unpackReplay(await response.json(),file==='city'?240:450)
          if (!signal.aborted) setFrames(samples)
        } catch { throw Error('The sample results could not load. Check your connection and retry.') }
      } else {
        const {samples,modelName}=await analyzeUpload(player,detailed,signal,progress)
        if (signal.aborted) return
        setModel(modelName)
        setFrames(samples)
      }
    }
    start().catch(e=>{
      if (!signal.aborted) setError(e.name==='Error' ? e.message : 'This browser could not process the frames. Try another clip or the included sample.')
    })
    const observer=new IntersectionObserver(([entry])=>{if(!entry.isIntersecting) player.pause()})
    observer.observe(player)
    const hide=()=>{if(document.hidden) player.pause()}
    document.addEventListener('visibilitychange',hide)
    return ()=>{
      controller.abort()
      observer.disconnect()
      document.removeEventListener('visibilitychange',hide)
      player.pause()
      player.removeAttribute('src')
      player.load()
      if (!demo) URL.revokeObjectURL(url)
    }
  },[file,detailed,demo,attempt])

  useEffect(()=>{
    if (!replay) return
    const player=video.current
    let callback
    if (player.requestVideoFrameCallback) {
      const tick=(_,frame)=>{
        setTime(frame.mediaTime)
        callback=player.requestVideoFrameCallback(tick)
      }
      callback=player.requestVideoFrameCallback(tick)
      return ()=>player.cancelVideoFrameCallback(callback)
    }
    const tick=()=>{setTime(player.currentTime);callback=requestAnimationFrame(tick)}
    callback=requestAnimationFrame(tick)
    return ()=>cancelAnimationFrame(callback)
  },[replay])

  function seek(i) {
    video.current.pause()
    video.current.currentTime=i/fps
    setTime(i/fps)
  }
  function toggle() {
    const player=video.current
    if (!player.paused) return player.pause()
    if (player.ended || index===frames.length-1) seek(0)
    player.play().catch(e=>{
      if (e.name!=='AbortError') setError('Playback failed. Try reopening the clip.')
    })
  }
  function download() {
    const samples=frames.map(({time,detections})=>({time,detections:detections.map(d=>({
      ...d,label:names[d.label],trackLabel:names[d.trackLabel],rawLabel:names[d.rawLabel]??null
    }))}))
    const data={width,height,model:'YOLO'+model,samplesPerSecond:fps,precomputed:demo,samples}
    const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'})
    const link=document.createElement('a')
    link.href=URL.createObjectURL(blob)
    link.download='edgetrack-video.json'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }
  return <div className="workspace">
    <div className="video-preview">
      <div className="monitor">
        <div className="frame" style={{aspectRatio:width/height,width:Math.min(100,width/height/1.5*100)+'%'}}>
          <video ref={video} playsInline muted preload="auto" aria-label="Selected video"
            onPlay={()=>setReplay(true)} onPause={()=>setReplay(false)}
            onEnded={()=>setTime((frames.length-1)/fps)}
            onError={e=>{if(e.currentTarget.hasAttribute('src')) setError(mediaError)}}/>
          {shown.map(({box:[x,y,r,b],label,track,interpolated})=>
            <div className={'box label-'+label} key={track} style={{
              left:x/width*100+'%',top:y/height*100+'%',width:(r-x)/width*100+'%',height:(b-y)/height*100+'%',
              borderStyle:interpolated && !replay ? 'dashed':'solid'}}>
              <span className="mono" style={{[x>width*.65?'right':'left']:-2,[y>height*.12?'bottom':'top']:'100%'}}>#{track}</span>
            </div>)}
        </div>
        <span className="video-id mono">{(finished ? time : progress.done/fps).toFixed(2)} s</span>
      </div>
      {finished && <div className="transport">
        <button aria-label="Previous frame" disabled={!index} onClick={()=>seek(index-1)}><ArrowLeft size={18}/></button>
        <button aria-label={replay?'Pause replay':'Play analysis'} onClick={toggle}>{replay?<Pause size={18}/>:<Play size={18}/>}</button>
        <input aria-label="Analyzed frame" type="range" min="0" max={frames.length-1} value={index} onChange={e=>seek(Number(e.target.value))}/>
        <button aria-label="Next frame" disabled={index===frames.length-1} onClick={()=>seek(index+1)}><ArrowRight size={18}/></button>
      </div>}
    </div>
    <div className="tools video-tools">
      <h3>Video analysis</h3>
      {error ? <>
        <p className="error" role="alert">{error}</p>
        <button className="action" onClick={()=>setAttempt(v=>v+1)}>Retry</button>
      </> : !finished ? <>
        <p role="status">{progress.message} {progress.total>0 && progress.done+' / '+progress.total+' frames'}</p>
        <progress value={progress.total ? progress.done : undefined} max={progress.total||1}/>
        {!demo && <p>Checking three frames per second on this device. Longer clips take more time.</p>}
      </> : <>
        <p>{demo ? 'Saved results · 30 fps' : 'On-device scan · 3 samples/s'} · YOLO{model}</p>
        <p>Numbers follow each head. Pause to see dashed boxes where the tracker filled a gap.</p>
        <div className="results">
          <div className="results-head mono">Frame {index+1} / {frames.length}
            <button onClick={download}><Download size={15}/>Video JSON</button>
          </div>
          <div className="video-results" data-lenis-prevent>
            {!shown.length && <p>No heads detected in this frame.</p>}
            {shown.map(d=><div className="result" key={d.track}>
              <span className={'dot label-'+d.label}/>#{d.track} {names[d.label]}
              {!replay && d.review && <small className="mono">{d.interpolated?'Gap':'Review'}</small>}
              <strong>{Math.round(d.confidence*100)}%</strong>
            </div>)}
            {!replay && shown.some(d=>d.rawLabel!=null && d.rawLabel!==d.label) &&
              <p className="track-note">A frame disagrees with its track. Check the original footage.</p>}
          </div>
        </div>
        <p className="privacy">Scores summarize the whole track. Check uncertain labels manually.</p>
      </>}
      <button className="plain" onClick={onExit}><RotateCcw size={16}/>{finished || error ? 'Reset' : 'Cancel analysis'}</button>
    </div>
  </div>
}
