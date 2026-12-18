import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import { SIZE, decode, clusters, decide } from './detection.js'

env.wasm.numThreads = 1
const models = new Map()
async function load(name) {
  if (!models.has(name)) {
    const model = await InferenceSession.create('/models/helmet-' + name + '.onnx', { executionProviders: ['wasm'] })
    models.set(name,model)
  }
  return models.get(name)
}

function tensor(ctx, flip=false) {
  const n=ctx.canvas.width
  const pixels=ctx.getImageData(0,0,n,n).data
  const rgb=new Float32Array(3*n*n)
  for (let i=0;i<n*n;i++) {
    const j=4*(flip ? i+n-1-2*(i%n) : i)
    rgb[i]=pixels[j]/255
    rgb[n*n+i]=pixels[j+1]/255
    rgb[2*n*n+i]=pixels[j+2]/255
  }
  return new Tensor('float32',rgb,[1,3,n,n])
}

function draw(source) {
  const {width,height}=source
  const scale=SIZE/Math.max(width,height)
  const w=Math.max(1, Math.round(width*scale)), h=Math.max(1, Math.round(height*scale))
  const x=Math.floor((SIZE-w)/2), y=Math.floor((SIZE-h)/2)
  const ctx=new OffscreenCanvas(SIZE,SIZE).getContext('2d',{willReadFrequently:true})
  ctx.fillStyle='#727272'
  ctx.fillRect(0,0,SIZE,SIZE)
  ctx.imageSmoothingQuality='high'
  ctx.drawImage(source,x,y,w,h)
  return {ctx,shape:{x,y,w,h,width,height}}
}

async function verify(model,source,[x,y,r,b]) {
  const px=(r-x)*0.22, py=(b-y)*0.22
  const left=Math.max(0,Math.floor(x-px)), top=Math.max(0,Math.floor(y-py))
  const width=Math.min(source.width,Math.ceil(r+px))-left
  const height=Math.min(source.height,Math.ceil(b+py))-top
  const ctx=new OffscreenCanvas(96,96).getContext('2d')
  ctx.imageSmoothingQuality='high'
  ctx.drawImage(source,left,top,width,height,0,0,96,96)
  const {logits}=await model.run({images:tensor(ctx)})
  const [a,bare]=logits.data
  return 1/(1+Math.exp(bare-a))
}

async function analyze({source,live,id,clip}) {
  const detectors=live ? ['11s'] : ['8n','11s']
  const {ctx,shape}=draw(source)
  const groups=[]
  for (const name of detectors) {
    if (!models.has(name)) postMessage({id,progress:'Loading YOLO'+name+'…'})
    const model=await load(name)
    postMessage({id,progress:'Locating heads…'})
    for (const flip of live ? [false] : [false,true]) {
      const {output0}=await model.run({images:tensor(ctx,flip)})
      groups.push(decode(output0.data, flip, shape))
    }
  }
  const verifier=live ? null : await load('26n')
  postMessage({id,progress:'Checking helmets…'})
  const detections=[]
  for (const item of clusters(groups)) {
    const p=live ? null : await verify(verifier,source,item.box)
    const detection=decide(item,p,groups.length)
    if (detection) {
      if(clip) detection.helmetScore=item.group[0].scores[0]
      detections.push(detection)
    }
  }
  return detections.sort((a,b) => b.confidence-a.confidence)
}

// Serialize jobs. Changing inputs mid-scan must never start competing WASM runs.
let jobs=Promise.resolve()
self.onmessage=({data}) => {
  jobs=jobs.then(async () => {
    const start=performance.now()
    try {
      const detections=await analyze(data)
      postMessage({id:data.id, detections, ms:Math.round(performance.now()-start)})
    } catch(error) {
      postMessage({id:data.id,error:error.message})
    } finally {
      data.source.close()
    }
  })
}
