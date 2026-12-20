import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import { SIZE, decode, clusters, decide, mergeZoom } from './detection.js'
import { regions, place } from './videoFrames.js'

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
  return rgbTensor(pixels,n,flip)
}

function rgbTensor(pixels,n,flip=false) {
  const rgb=new Float32Array(3*n*n)
  for (let i=0;i<n*n;i++) {
    const j=4*(flip ? i+n-1-2*(i%n) : i)
    rgb[i]=pixels[j]/255
    rgb[n*n+i]=pixels[j+1]/255
    rgb[2*n*n+i]=pixels[j+2]/255
  }
  return new Tensor('float32',rgb,[1,3,n,n])
}

function draw(source,region=[0,0,source.width,source.height]) {
  const [sx,sy,width,height]=region
  const scale=SIZE/Math.max(width,height)
  const w=Math.max(1, Math.round(width*scale)), h=Math.max(1, Math.round(height*scale))
  const x=Math.floor((SIZE-w)/2), y=Math.floor((SIZE-h)/2)
  const ctx=new OffscreenCanvas(SIZE,SIZE).getContext('2d',{willReadFrequently:true})
  ctx.fillStyle='#727272'
  ctx.fillRect(0,0,SIZE,SIZE)
  ctx.imageSmoothingQuality='high'
  ctx.drawImage(source,sx,sy,width,height,x,y,w,h)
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

async function videoPass({pixels,shape,id,modelName='11s'}) {
  if (!models.has(modelName)) postMessage({id,progress:'Loading YOLO'+modelName+'…'})
  const model=await load(modelName)
  const {output0}=await model.run({images:rgbTensor(pixels,SIZE)})
  return decode(output0.data,false,shape)
}

async function analyze({source,live,id,detailed}) {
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
    const detection=decide(item,p,groups.length,detailed && !live ? 0 : .20)
    if (detection) {
      if(live) detection.helmetScore=item.group[0].scores[0]
      detections.push(detection)
    }
  }
  if (detailed && !live) {
    postMessage({id,progress:'Scanning small helmets…'})
    const model=await load('11s')
    const zoom=[]
    for (const region of regions(source.width,source.height,true).slice(1)) {
      const {ctx,shape}=draw(source,region)
      const {output0}=await model.run({images:tensor(ctx)})
      zoom.push(place(decode(output0.data,false,shape),region,true))
    }
    return mergeZoom(detections,zoom)
  }
  return detections.sort((a,b) => b.confidence-a.confidence)
}

// Serialize jobs. Changing inputs mid-scan must never start competing WASM runs.
let jobs=Promise.resolve()
self.onmessage=({data}) => {
  jobs=jobs.then(async () => {
    const start=performance.now()
    try {
      const detections=await (data.pixels ? videoPass(data) : analyze(data))
      postMessage({id:data.id, detections, ms:Math.round(performance.now()-start)})
    } catch(error) {
      postMessage({id:data.id,error:error.message})
    } finally {
      data.source?.close()
    }
  })
}
