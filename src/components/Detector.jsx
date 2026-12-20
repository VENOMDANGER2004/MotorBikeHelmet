import { useEffect, useRef, useState, lazy, Suspense } from 'react'
import { Film, Video, Camera, Play, LockKeyhole, X, Scan, Download, LoaderCircle, RotateCcw } from 'lucide-react'
import { names } from '../detection'
import { liveTracker } from '../videoTracks'
import ImageDropzone from './ImageDropzone'
import './detector.css'

const VideoAnalysis = lazy(() => import('./VideoAnalysis'))
const sample = '/street.webp'
const stop = stream => stream?.getTracks().forEach(track => track.stop())

function Results({result,live}) {
  function save() {
    const a=document.createElement('a')
    const data={...result, detections:result.detections.map(d=>({...d,label:names[d.label]}))}
    a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
    a.download='edgetrack.json'
    a.click()
    setTimeout(()=> URL.revokeObjectURL(a.href),1000)
  }
  return <div className="results">
    <div className="results-head mono">Results · {result.ms} ms
      {!live && <button onClick={save}><Download size={15}/>JSON</button>}
    </div>
    {result.detections.length===0 && <p>No heads found. Try a closer, well-lit view.</p>}
    {result.detections.map(({label,confidence,review},i)=>
      <div className="result" key={i}>
        <span className={'dot label-'+label}/>{names[label]}
        {review && <small className="mono">Review</small>}
        <strong>{Math.round(confidence*100)}%</strong>
      </div>)}
    {!!result.detections.length && <p>Scores reflect model confidence. Check flagged results manually.</p>}
  </div>
}

export default function Detector() {
  const section=useRef(null), worker=useRef(null), video=useRef(null), stream=useRef(null)
  const generation=useRef(0)
  const picker=useRef(null)
  const tracker=useRef(null)
  const [detailed,setDetailed]=useState(false)
  const [clip,setClip]=useState(null)
  const [photo,setPhoto]=useState(sample)
  const [live,setLive]=useState(false)
  const [busy,setBusy]=useState('')
  const [result,setResult]=useState(null)
  const [error,setError]=useState('')
  const [ratio,setRatio]=useState(1.5)

  function cancel() {
    generation.current++
    stop(stream.current)
    stream.current=null
    if (video.current) video.current.srcObject=null
    if (worker.current) {
      worker.current.onmessage=null
      worker.current.onerror=null
    }
    setClip(null)
    setLive(false)
    setResult(null)
    setError('')
    setBusy('')
  }
  function openVideo(file) {
    if(!file) return
    cancel()
    worker.current?.terminate()
    worker.current=null
    setClip(file)
  }
  function reset() {
    cancel()
    setPhoto(sample)
    setRatio(1.5)
  }
  function fail(message) {
    cancel()
    setError(message)
  }

  async function analyze(source,id,camera=false) {
    if(id!==generation.current) return
    const width=source.videoWidth || source.naturalWidth
    const height=source.videoHeight || source.naturalHeight
    setRatio(width/height)
    try {
      const frame=await createImageBitmap(source)
      if(id!==generation.current) { frame.close(); return }
      if(!worker.current) worker.current=new Worker(new URL('../inference.worker.js',import.meta.url),{type:'module'})
      const failed=() => {
        worker.current?.terminate()
        worker.current=null
        fail('The model could not run. Check your connection and try a current browser.')
      }
      worker.current.onerror=failed
      worker.current.onmessage=({data}) => {
        if(id!==generation.current || data.id!==id) return
        if(data.error) return failed()
        if(data.progress) {
          if(!camera || data.progress.startsWith('Loading')) setBusy(data.progress)
          return
        }
        setBusy('')
        const detections=camera ? tracker.current(data.detections,performance.now()/1000) : data.detections
        setResult({width,height,ms:data.ms,detections})
        if(camera) requestAnimationFrame(()=>analyze(source,id,true))
      }
      worker.current.postMessage({id,source:frame,live:camera,detailed:!camera && detailed},[frame])
    } catch {
      if(id===generation.current) fail('Cannot analyze this frame. Try a JPEG or a different browser.')
    }
  }

  async function scan(url) {
    cancel()
    const id=generation.current
    setBusy('Opening image…')
    const source=new Image()
    source.src=url
    try {
      await source.decode()
      if(id!==generation.current) return
      if(source.naturalWidth*source.naturalHeight>24000000) throw Error()
      setPhoto(url)
      analyze(source,id)
    } catch {
      if(id===generation.current) fail('Use a readable image up to 24 megapixels.')
    }
  }

  async function startCamera() {
    cancel()
    const id=generation.current
    setBusy('Waiting for camera…')
    tracker.current=liveTracker()
    setLive(true)
    try {
      const media=await navigator.mediaDevices.getUserMedia({
        video:{facingMode:{ideal:'environment'},width:{ideal:1280}},audio:false
      })
      if(id!==generation.current) return stop(media)
      stream.current=media
      const el=video.current
      el.srcObject=media
      media.getVideoTracks()[0].onended=()=>{ if(id===generation.current) reset() }
      await el.play()
      if(id===generation.current) {
        setBusy('Starting detector…')
        analyze(el,id,true)
      }
    } catch {
      if(id===generation.current) {
        reset()
        setError('Camera unavailable. Allow camera access on HTTPS or upload an image.')
      }
    }
  }

  function freeze() {
    const el=video.current
    const frame=document.createElement('canvas')
    frame.width=el.videoWidth
    frame.height=el.videoHeight
    frame.getContext('2d').drawImage(el,0,0)
    scan(frame.toDataURL('image/jpeg',0.95))
  }

  useEffect(()=>{
    const observer=new IntersectionObserver(([entry])=>{
      if(!entry.isIntersecting && live) reset()
    })
    observer.observe(section.current)
    const hide=()=>{if(document.hidden && live) reset()}
    document.addEventListener('visibilitychange',hide)
    return ()=>{observer.disconnect();document.removeEventListener('visibilitychange',hide)}
  },[live])
  useEffect(()=>()=>{ generation.current++; stop(stream.current); worker.current?.terminate() },[])

  return <section id="detector" className="section detector" ref={section}>
    <div className="eyebrow mono"><span className="stripes"/>On-device vision</div>
    <h2>Detector</h2>
    {clip ? <Suspense fallback={<p role="status">Opening video…</p>}>
      <VideoAnalysis file={clip} detailed={detailed} onExit={reset}/>
    </Suspense> : <div className="workspace">
      <div className="monitor">
        <div className="frame" style={{aspectRatio:ratio,width:Math.min(100,ratio/1.5*100)+'%'}}>
          <video ref={video} playsInline muted hidden={!live}/>
          {!live && <img src={photo} loading="lazy" decoding="async" fetchPriority="low" alt={photo===sample?'Sample street scene with two motorcyclists':'Selected frame for helmet analysis'}/>}
          {result?.detections.map(({box:[x,y,r,b],label,track},i)=>
            <div className={'box label-'+label} key={track??i} style={{
              left:x/result.width*100+'%',top:y/result.height*100+'%',
              width:(r-x)/result.width*100+'%',height:(b-y)/result.height*100+'%'}}>
              <span className="mono" style={{[x>result.width*0.65?'right':'left']:-2,
                [y>result.height*0.15?'bottom':'top']:'100%'}}>{names[label]}</span>
            </div>)}
        </div>
        {busy && <div className="scanning mono" role="status"><LoaderCircle size={20}/>{busy}</div>}
        <span className="video-id mono">{live?'● Camera':photo===sample?'Sample  /  01':'Still frame'}</span>
      </div>
      <div className="tools">
        {live ? <>
          <h3>Camera</h3>
          <p>Freeze a frame for a second check with both detectors.</p>
          <button className="action upload" onClick={freeze} disabled={!result}><Scan size={19}/>Freeze &amp; check</button>
          <button className="action" onClick={reset}><X size={19}/>Stop camera</button>
        </> : <>
          <h3>Check a rider</h3>
          <p>Analyze a photo, a video file or a live camera feed. Short, close-up clips work best.</p>
          <div className="source-actions">
            <ImageDropzone onChange={scan} onError={fail} disabled={!!busy}/>
            <input hidden type="file" ref={picker} accept="video/*" onChange={e=>{openVideo(e.target.files[0]);e.target.value=''}}/>
            <button className="action" onClick={()=>picker.current.click()} disabled={!!busy}><Video size={19}/>Upload video</button>
            <button className="action camera" onClick={startCamera} disabled={!!busy}><Camera size={19}/>Use camera</button>
          </div>
          {!busy && !result && <label className="detail-option"><input type="checkbox" checked={detailed}
            onChange={e=>setDetailed(e.target.checked)}/>Scan small helmets in photos and videos (slower)</label>}
          {busy || result ? <button className="plain" onClick={reset}><RotateCcw size={16}/>{busy?'Cancel':'Reset'}</button>
            : <div className="examples"><button className="plain" onClick={()=>scan(sample)}><Play size={15} fill="currentColor"/>Run sample</button>
              <button className="plain" onClick={()=>openVideo('traffic')}><Film size={16}/>Analyze clip</button>
              <button className="plain" onClick={()=>openVideo('city')}><Film size={16}/>No-helmet clip</button></div>}
        </>}
        {error && <p className="error" role="alert">{error}</p>}
        <div aria-live={live?'off':'polite'}>
          {result && <Results result={result} live={live}/>}
        </div>
        <p className="privacy"><LockKeyhole size={16}/> Your media stays on this device.</p>
      </div>
    </div>}
    <p className="caution">For visual review only. The detector can miss riders and mistake bystanders for riders.</p>
  </section>
}
