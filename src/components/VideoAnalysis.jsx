import { useEffect, useRef, useState } from 'react'
import { Download, Pause, Play, RotateCcw, ArrowLeft, ArrowRight } from 'lucide-react'
import { names } from '../detection'
import { assignTracks } from '../tracks'

export default function VideoAnalysis({file, onExit}) {
  const video=useRef(null)
  const [frames,setFrames]=useState([])
  const [total,setTotal]=useState(0)
  const [index,setIndex]=useState(0)
  const [ratio,setRatio]=useState(1.5)
  const [error,setError]=useState('')
  const [replay,setReplay]=useState(false)
  const [progress,setProgress]=useState('Opening clip…')
  const finished=total>0 && total===frames.length
  const shown=frames[index]

  useEffect(()=>{
    const player=video.current
    const url=file===true ? '/traffic.webm' : URL.createObjectURL(file)
    const worker=new Worker(new URL('../inference.worker.js',import.meta.url),{type:'module'})
    let closed=false, count=0, nextId=1
    const history=[]
    function fail() {
      if(closed) return
      closed=true
      worker.terminate()
      setError('Could not read this clip. Check the connection or try a browser-compatible MP4 or WebM file.')
    }
    async function check() {
      try {
        const source=await createImageBitmap(player)
        if(closed) return source.close()
        worker.postMessage({id:history.length,source,live:true,clip:true},[source])
      } catch { fail() }
    }
    player.onerror=fail
    worker.onerror=fail
    worker.onmessage=({data})=>{
      if(closed || data.id!==history.length) return
      if(data.error) return fail()
      if(data.progress) {
        if(!history.length) setProgress(data.progress)
        return
      }
      const {detections,counter}=assignTracks(history.at(-1)?.detections||[],data.detections,nextId)
      nextId=counter
      history.push({time:data.id/3,detections})
      setFrames([...history])
      setIndex(history.length-1)
      if(history.length<count) {
        setProgress('Checking video…')
        player.currentTime=history.length/3
      } else {
        player.onseeked=null
        worker.terminate()
        player.currentTime=0
        setIndex(0)
      }
    }
    player.onloadeddata=()=>{
      if(!Number.isFinite(player.duration) || !player.duration) return fail()
      count=Math.ceil(player.duration*3)
      setTotal(count)
      setRatio(player.videoWidth/player.videoHeight)
      player.onseeked=check
      check()
    }
    player.src=url
    return ()=>{
      closed=true
      worker.terminate()
      player.onloadeddata=player.onseeked=player.onerror=null
      player.removeAttribute('src')
      player.load()
      if(file!==true) URL.revokeObjectURL(url)
    }
  },[file])

  useEffect(()=>{
    if(!replay) return
    const timer=setInterval(()=>{
      setIndex(i=>Math.min(frames.length-1,i+1))
    },1000/3)
    return ()=>clearInterval(timer)
  },[replay,frames.length])
  useEffect(()=>{
    if(finished) video.current.currentTime=index/3
    if(index===frames.length-1) setReplay(false)
  },[finished,index,frames.length])

  function seek(i) {
    setReplay(false)
    setIndex(i)
  }
  function download() {
    const {videoWidth:width,videoHeight:height}=video.current
    const samples=frames.map(({time,detections})=>({time,detections:detections.map(({history,...d})=>({...d,label:names[d.label],trackLabel:names[d.trackLabel]}))}))
    const blob=new Blob([JSON.stringify({width,height,samplesPerSecond:3,samples},null,2)],{type:'application/json'})
    const link=document.createElement('a')
    link.href=URL.createObjectURL(blob)
    link.download='edgetrack-video.json'
    link.click()
    setTimeout(()=>URL.revokeObjectURL(link.href),1000)
  }
  return <div className="workspace">
    <div>
      <div className="monitor">
        <div className="frame" style={{aspectRatio:ratio,width:Math.min(100,ratio/1.5*100)+'%'}}>
          <video ref={video} playsInline muted preload="auto" aria-label="Selected video"/>
          {finished && shown?.detections.map(({box:[x,y,r,b],label,track})=>{
            const {videoWidth:w,videoHeight:h}=video.current
            return <div className={'box label-'+label} key={track} style={{
              left:x/w*100+'%',top:y/h*100+'%',width:(r-x)/w*100+'%',height:(b-y)/h*100+'%'}}>
              <span className="mono" style={{[x>w*.65?'right':'left']:-2,[y>h*.15?'bottom':'top']:'100%'}}>#{track} {names[label]}</span>
            </div>
          })}
        </div>
        <span className="video-id mono">Video / {((finished ? index : frames.length)/3).toFixed(2)} s</span>
      </div>
      {finished && <div className="transport">
        <button aria-label="Previous frame" disabled={!index} onClick={()=>seek(index-1)}><ArrowLeft size={18}/></button>
        <button aria-label={replay?'Pause replay':'Play analysis'} onClick={()=>{
          if(index===frames.length-1) setIndex(0)
          setReplay(!replay)
        }}>{replay?<Pause size={18}/>:<Play size={18}/>}</button>
        <input aria-label="Analyzed frame" type="range" min="0" max={frames.length-1} value={index} onChange={e=>seek(Number(e.target.value))}/>
        <button aria-label="Next frame" disabled={index===frames.length-1} onClick={()=>seek(index+1)}><ArrowRight size={18}/></button>
      </div>}
    </div>
    <div className="tools">
      <h3>Video analysis</h3>
      {error ? <p className="error" role="alert">{error}</p> : !finished ? <>
        <p role="status">{progress} {frames.length} / {total} frames</p>
        <progress value={frames.length} max={total||1}/>
        <p>Checking three frames per second on this device. Longer clips take more time.</p>
      </> : <>
        <p>Play or step through {total} sampled frames. A track number links matching heads across consecutive frames.</p>
        <div className="results">
          <div className="results-head mono">Frame {index+1} / {total}
            <button onClick={download}><Download size={15}/>Video JSON</button>
          </div>
          {!shown.detections.length && <p>No heads detected in this frame.</p>}
          {shown.detections.map(d=><div className="result" key={d.track}>
            <span className={'dot label-'+d.label}/>#{d.track} {names[d.label]}
            {d.review && <small className="mono">Review</small>}
            <strong>{Math.round(d.confidence*100)}%</strong>
          </div>)}
          {shown.detections.filter(d=>d.trackLabel!==d.label).map(d=>
            <p className="track-note" key={d.track}>Check #{d.track}. The last few frames suggest “{names[d.trackLabel]}”.</p>)}
        </div>
        <p className="privacy">Brief events can fall between samples. Check the original clip before acting.</p>
      </>}
      <button className="plain" onClick={onExit}><RotateCcw size={16}/>{finished || error ? 'Reset' : 'Cancel analysis'}</button>
    </div>
  </div>
}
