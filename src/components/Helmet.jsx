import { useEffect, useRef, useState } from 'react'
import { PerspectiveCamera, Scene, WebGLRenderer } from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RotateCcw, Grid2X2, MoveHorizontal } from 'lucide-react'
import { makeHelmet } from './helmetMesh'

export default function Helmet({step}) {
  const host=useRef(null)
  const controller=useRef(null)
  const [wire,setWire]=useState(false)
  const [fallback,setFallback]=useState(false)
  useEffect(()=>{
    const canvas=host.current
    if (!canvas.getContext('webgl2',{antialias:true,alpha:true})) {
      setFallback(true)
      return
    }
    const renderer=new WebGLRenderer({canvas,antialias:true,alpha:true})
    renderer.setPixelRatio(Math.min(window.devicePixelRatio,2))
    const scene=new Scene()
    const camera=new PerspectiveCamera(31,1,.1,50)
    camera.position.set(0,.3,5.4)
    const mesh=makeHelmet()
    scene.add(mesh)
    const controls=new OrbitControls(camera,canvas)
    controls.enablePan=false
    controls.enableZoom=false
    controls.minPolarAngle=.45
    controls.maxPolarAngle=2.65
    controls.rotateSpeed=.66
    const render=()=>renderer.render(scene,camera)
    function resize() {
      const {clientWidth:w,clientHeight:h}=canvas
      if(!w || !h) return
      camera.aspect=w/h
      camera.updateProjectionMatrix()
      renderer.setSize(w,h,false)
      render()
    }
    controls.addEventListener('change',render)
    const observer=new ResizeObserver(resize)
    observer.observe(canvas)
    resize()
    let frame
    controller.current={
      pose(step,wire) {
        cancelAnimationFrame(frame)
        const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches
        const from=mesh.rotation.y
        const to=[-1.05,1.05,-.2,.6][step??0]
        mesh.children.forEach(part=>{part.material.wireframe=wire})
        const start=performance.now()
        const move=now=>{
          const t=reduced ? 1 : Math.min(1,Math.max(0,(now-start)/780))
          mesh.rotation.y=from+(to-from)*(1-(1-t)**3)
          render()
          if(t<1) frame=requestAnimationFrame(move)
        }
        move(start)
      },
      reset:()=>controls.reset(),
      key(key) {
        const dir=key==='ArrowLeft' ? -.17 : .17
        camera.position.applyAxisAngle(mesh.up,dir)
        controls.update()
      }
    }
    return ()=>{
      cancelAnimationFrame(frame)
      observer.disconnect()
      controls.dispose()
      mesh.children.forEach(p=>{p.geometry.dispose();p.material.dispose()})
      renderer.dispose()
    }
  },[])
  useEffect(()=>controller.current?.pose(step,wire),[step,wire])

  if(fallback) return <div className="poster"><img src="/rider.webp" alt="Full-face racing helmet"/><p>Enable WebGL for rotation.</p></div>
  return <>
    <canvas ref={host} tabIndex={0} aria-label="3D motorcycle helmet. Drag or use left and right arrow keys to rotate."
      onKeyDown={e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();controller.current.key(e.key)}}}/>
    <div className="model-controls mono">
      <span><MoveHorizontal size={18}/>Drag to rotate</span>
      <button aria-label="Toggle wireframe" title="Toggle wireframe" aria-pressed={wire} onClick={()=>setWire(v=>!v)}><Grid2X2 size={18}/></button>
      <button aria-label="Reset rotation" title="Reset rotation" onClick={()=>controller.current.reset()}><RotateCcw size={18}/></button>
    </div>
  </>
}
