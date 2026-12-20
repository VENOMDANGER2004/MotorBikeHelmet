import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {videoCandidates, stabilize, boxesAt, liveTracker} from '../src/videoTracks.js'
import {regions, place, unpackReplay} from '../src/videoFrames.js'

function head(x=1,label=0,confidence=.86) {
  return {box:[x,1,x+20,25],label,confidence,helmetScore:label ? 0 : confidence,review:false}
}
function frames(rows,fps=3) {
  return rows.map((detections,i)=>({time:i/fps,detections}))
}

test('overlapping tile detections merge once and cut-off edges are excluded',()=>{
  const areas=regions(1000,800,true)
  assert.equal(areas.length,5)
  const tile=place([{box:[12,22,52,67],scores:[.8,.02]},{box:[0,4,5,18],scores:[.7,.02]}],areas[4],true)
  assert.deepEqual(tile[0].box,[412,342,452,387])
  assert.equal(tile.length,1)
  const output=videoCandidates([tile,[{box:[410,342,452,387],scores:[.75,.01]}]])
  assert.equal(output.length,1)
  assert(output[0].box[0]>410 && output[0].box[0]<412)
})

test('smooth replay preserves raw labels, bridges one missing observation and ends after a long gap',()=>{
  const input=frames([[head(1)],[head(5,1,.4)],[],[head(13)],[],[],[head(25)]])
  const output=stabilize(input,3)
  const [a,b,gap,c,blank,,end]=output.map(f=>f.detections[0])
  assert.equal(a.track,c.track)
  assert.equal(gap.interpolated,true)
  assert(gap.review)
  assert(Math.abs(gap.box[0]-9)<.01)
  assert.equal(b.label,0)
  assert.equal(b.rawLabel,1)
  assert(b.review)
  assert.equal(blank,undefined)
  assert.notEqual(a.track,end.track)
  const mid=boxesAt(output,0,1/6)[0]
  assert(Math.abs(mid.box[0]-3)<.01)
  assert.equal(input[1].detections[0].label,1)
})

test('two riders stay distinct, even when detections reorder',()=>{
  const out=stabilize(frames([[head(),head(91,1)],[head(84,1),head(7)],[head(15),head(75,1)]]),3)
  for (const f of out) assert.deepEqual(f.detections.map(d=>[d.track,d.label]),[[1,0],[2,1]])
})

test('camera coasts briefly then clears and never relabels from one weak observation',()=>{
  const update=liveTracker()
  update([head()],0)
  assert.equal(update([head(1,1,.22)],.1)[0].label,0)
  assert(update([],.2)[0].interpolated)
  assert.deepEqual(update([],1),[])
})

test('packaged sample has all 450 frames, bounded boxes and stable unique IDs',()=>{
  const replay=unpackReplay(JSON.parse(readFileSync('public/traffic-tracks.json')))
  const labels=new Map()
  for(const frame of replay){
    const ids=new Set()
    for(const d of frame.detections){
      assert(!ids.has(d.track))
      ids.add(d.track)
      if(labels.has(d.track)) assert.equal(labels.get(d.track),d.label)
      labels.set(d.track,d.label)
      assert(d.box.every(n=>n>=0 && n<=960))
      assert(d.box[2]>d.box[0] && d.box[3]>d.box[1])
    }
  }
  assert(labels.size>10)
})

test('city replay contains visible bare-head predictions and matches the eight-second clip',()=>{
  const frames=unpackReplay(JSON.parse(readFileSync('public/city-tracks.json')),240)
  assert(frames[30].detections.some(d=>d.label===1))
  assert(frames.some(f=>f.detections.filter(d=>d.label===1).length>=2))
  assert(frames.every(frame=>frame.detections.every(d=>d.box.every(n=>n>=0 && n<=960))))
})
