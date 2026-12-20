// Share the actual browser postprocessing with the renderer and the benchmark.
import {readFileSync,writeFileSync} from 'node:fs'
import {videoCandidates,stabilize} from '../src/videoTracks.js'

const [root,clip='demo'] = process.argv.slice(2)
const asset = {demo:'traffic',fine:'traffic',city:'city'}[clip]
const fps = asset ? 30 : 3
const raw = readFileSync(root+'/'+clip+'.jsonl','utf8').trim().split('\n').map(line=>JSON.parse(line))
if (raw.length !== ({demo:450,fine:450,city:240,1:32,2:61})[clip]) throw Error('Unexpected frame count')
const samples = raw.map(({groups,time})=>({time,detections:videoCandidates(groups)}))
const replay = stabilize(samples,fps,{movingTraffic:Boolean(asset)})
if (!asset) {
  const standard = raw.map(({groups,time})=>({time,detections:videoCandidates([groups[0]])}))
  writeFileSync(root+'/'+clip+'-standard.json',JSON.stringify(stabilize(standard,fps)))
}
const round = (key,value)=>typeof value==='number' ? Math.round(value*10000)/10000 : value
writeFileSync(root+'/'+clip+'-tracked.json',JSON.stringify(replay,round))
if (asset) {
  // Compact rows keep mobile sample playback independent of the inference runtime.
  const rows=replay.map(f=>f.detections.map(d=>[
    d.track,d.label,Math.round(100*d.confidence),...d.box.map(x=>Math.round(x*10)/10),
    d.rawLabel??null,d.rawConfidence==null?null:Math.round(d.rawConfidence*100),Number(d.review)
  ]))
  writeFileSync('public/'+asset+'-tracks.json',JSON.stringify({fps,frames:rows}))
}
const detections=replay.flatMap(f=>f.detections)
console.log(clip,raw.length,'frames,',detections.length,'boxes,',
  detections.filter(d=>d.interpolated).length,'bridged,',
  new Set(detections.map(d=>d.track)).size,'tracks')
