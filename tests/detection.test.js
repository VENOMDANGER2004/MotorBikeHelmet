import {test} from 'node:test'
import assert from 'node:assert/strict'
import {decode, clusters, decide, overlap, mergeZoom} from '../src/detection.js'

test('letterbox padding, duplicate suppression and reflection map back to source coordinates',()=>{
  const shape={width:1280,height:640,w:640,h:320,x:0,y:160}
  const raw=[100,101,200,200,20,20,20,20,.9,.8,.04,.05]
  assert.deepEqual(decode(raw,false,shape).map(d=>d.box),[[180,60,220,100]])
  assert.deepEqual(decode(raw,true,shape).map(d=>d.box),[[1060,60,1100,100]])
  assert.equal(overlap([0,0,0,0],[0,0,0,0]),0)
})

test('matching detections merge and verifier conflict changes review only',()=>{
  const item={box:[30,20,55,55],scores:[.01,.95],score:.95}
  const group=clusters([[item],[item],[item],[item]])
  assert.equal(group.length,1)
  const agreed=decide(group[0],.03,4)
  assert.equal(agreed.label,1)
  assert.equal(agreed.review,false)
  assert.deepEqual(decide(group[0],.99,4),{...agreed,review:true})
  assert.equal(decide(clusters([[item],[],[],[]])[0],.03,4).review,true)
})

test('no vote from padding and no duplicate vote from a view',()=>{
  const item={box:[10,12,30,36],scores:[.01,.4],score:.4}
  assert.equal(clusters([[item,item],[item]]).length,2)
  assert.equal(decide(clusters([[item],[],[],[]])[0],.02,4),null)
  assert.deepEqual(clusters([[{...item,box:[0,0,0,0]}]]),[])
})

import {assignTracks} from '../src/tracks.js'
test('video uses one-to-one links, flags class changes and restarts after gaps',()=>{
  const first={box:[1,1,21,21],label:0,helmetScore:.9,confidence:.9,review:false}
  const previous=[{...first,track:2}]
  const next=assignTracks(previous,[{...first,label:1,helmetScore:.2},{...first,box:[140,140,160,160]}],3)
  assert.deepEqual(next.detections.map(d=>d.track),[2,3])
  assert(next.detections[0].review)
  assert.equal(assignTracks([], [first],next.counter).detections[0].track,4)
})

test('temporal disagreement flags a one-frame change without overwriting the frame label',()=>{
  const head={box:[10,10,90,90],label:0,helmetScore:.9,confidence:.9,review:false}
  const a=assignTracks([], [head], 1)
  const b=assignTracks(a.detections,[{...head,label:1,helmetScore:0,confidence:.65}],a.counter)
  assert.equal(b.detections[0].label,1)
  assert.equal(b.detections[0].trackLabel,0)
  assert.equal(b.detections[0].review,true)
})

test('zoom supports a weak prediction once and flags new heads for review',()=>{
  const box=[1,1,11,11], extra=[30,5,40,15]
  const full=[{box,label:0,confidence:.18,review:true}]
  const tile=[{box,score:.9,scores:[.9,.01]},{box:extra,score:.84,scores:[.05,.84]}]
  const output=mergeZoom(full,[tile,tile])
  assert.equal(output.length,2)
  assert(Math.abs(output[0].confidence-.36)<1e-6)
  assert.equal(full[0].confidence,.18)
  assert.deepEqual(output[1],{box:extra,label:1,confidence:.21,review:true})
})
