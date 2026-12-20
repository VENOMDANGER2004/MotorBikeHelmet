import { clusters, overlap } from './detection.js'
import { linkScore } from './tracks.js'

const mix = (a, b, t) => a.map((v, i) => v + t * (b[i] - v))
const diameter = ([x,y,r,b]) => Math.max(1, (r - x + b - y) / 2)
const center = ([x,y,r,b]) => [(x+r)/2, (y+b)/2]

// A head near an edge is normally present in just one tile. Missing votes from
// unrelated regions should not reduce its score.
export function videoCandidates(groups) {
  const proposals = clusters(groups.map(view => view.map(d => ({ ...d, score: Math.max(...d.scores) }))))
  const kept = []
  for (const {group,box} of proposals) {
    const aspect = (box[3]-box[1])/(box[2]-box[0])
    if (aspect < .6 || aspect > 2.2) continue
    if (kept.some(d => overlap(box,d.box) > .4)) continue
    const total = group.reduce((s,d) => s + d.score, 0)
    const scores = [0,1].map(i => group.reduce((s,d) => s + d.scores[i] * d.score, 0) / total)
    const confidence = Math.max(...scores)
    if (confidence < .12) continue
    kept.push({box, label: Number(scores[1] > scores[0]), confidence, helmetScore: scores[0],
      review: confidence < .5 || group.some(d => d.scores[0] > d.scores[1]) && group.some(d => d.scores[0] < d.scores[1])})
  }
  return kept
}

function project(observations, time) {
  const last = observations.at(-1)
  const first = observations[Math.max(0,observations.length-5)]
  if (last.time <= first.time) return last
  const [x,y] = center(last.box)
  const [u,v] = center(first.box)
  const dt = (time-last.time)/(last.time-first.time)
  return {...last, box:last.box.map((p,i) => p + dt * (i%2 ? y-v : x-u))}
}

// Resolve conflicts across all heads before accepting a match. Short gaps may
// be bridged only when a later observation supports the predicted motion.
function associate(tracks, detections, time, fps) {
  const pairs = []
  for (const track of tracks) {
    const pred = project(track, time)
    const [x,y] = center(pred.box)
    const dt = time - pred.time
    for (const d of detections) {
      const [u,v] = center(d.box)
      const ratio = diameter(d.box) / diameter(pred.box)
      const distance = Math.hypot(x-u,y-v) / diameter(pred.box)
      const gate = Math.min(3.3, .48 + dt * (track.length > 1 ? 5 : 9))
      if (distance > gate || ratio < .5 || ratio > 2) continue
      const score = linkScore(pred,d) + 1.8*overlap(pred.box,d.box) - .8*distance -
        .9*Math.abs(Math.log(ratio)) - .12*Math.max(0,dt*fps-1)
      pairs.push({track, d, score})
    }
  }
  const used = new Set()
  const matches = new Map()
  for (const {track,d} of pairs.sort((a,b) => b.score-a.score)) {
    if (used.has(track) || matches.has(d)) continue
    used.add(track)
    matches.set(d,track)
  }
  return matches
}

function smoothBox(track, i, radius) {
  const current = track[i]
  const window = track.slice(Math.max(0,i-radius),i+radius+1)
  // Weighted local linear regression avoids the lag of a trailing average.
  let w=0, x=0, xx=0
  const y=[0,0,0,0], xy=[0,0,0,0]
  for (const d of window) {
    const t = d.time-current.time
    const weight = Math.max(.2, d.confidence) / (1 + Math.abs(d.index-current.index))
    w+=weight
    x+=weight*t
    xx+=weight*t*t
    d.box.forEach((p,k) => { y[k]+=weight*p; xy[k]+=weight*t*p })
  }
  const det = w*xx - x*x
  if (det < 1e-10) return current.box
  // Constrain each estimate to the observed range to avoid overshoot at edges.
  const box = y.map((p,k) => {
    const coord=window.map(d=>d.box[k])
    return Math.max(Math.min(...coord), Math.min(Math.max(...coord), (p*xx-xy[k]*x)/det))
  })
  return box[0]<box[2] && box[1]<box[3] ? box : current.box
}

export function stabilize(samples, fps, {movingTraffic=false}={}) {
  const tracks = []
  const output = samples.map(({time}) => ({time, detections:[]}))
  let active = []
  for (const [index, {time, detections}] of samples.entries()) {
    active = active.filter(track => time-track.at(-1).time <= Math.max(2/fps,.4)+1e-5)
    const matches = associate(active,detections,time,fps)
    for (const d of detections) {
      let track = matches.get(d)
      if (!track) {
        track = []
        active.push(track)
        tracks.push(track)
      }
      track.push({...d,index,time})
    }
  }
  let id=0
  for (const track of tracks) {
    const peak = track.reduce((v,d) => Math.max(v,d.confidence),0)
    if (peak < .20 || (track.length === 1 && peak < .5 && samples.length > 1)) continue
    if (fps >= 15 && track.length < 3 && peak < .65) continue
    const vote = track.reduce((s,d) => s + (d.label ? -1 : 1) * d.confidence**2, 0)
    const label = Number(vote < 0)
    const confidence = track.reduce((s,d) => s + (label===d.label ? d.confidence : 0), 0)/track.length
    if (movingTraffic) {
      // The fixed road camera also sees people on the sidewalk. Reject weak,
      // near-static tracks only in that setting. Uploads may include parked bikes.
      const [x,y] = center(track[0].box)
      const [u,v] = center(track.at(-1).box)
      const speed = Math.hypot(x-u,y-v) / diameter(track[0].box) /
        Math.max(1/fps,track.at(-1).time-track[0].time)
      if ((speed < 1 && confidence < .5) || peak < .32) continue
      if (track.every(d=>d.box[1]<2 || d.box[0]<2)) continue
    }
    const base = {track:++id,label,trackLabel:label,confidence}
    let previous
    for (const [i,d] of track.entries()) {
      const box = smoothBox(track,i,Math.max(1,Math.round(fps*.15)))
      if (previous) {
        for (let j=previous.index+1; j<d.index; j++) {
          const fraction = (samples[j].time-previous.time)/(d.time-previous.time)
          output[j].detections.push({...base,box:mix(previous.box,box,fraction),review:true,interpolated:true})
        }
      }
      output[d.index].detections.push({...base,box,rawLabel:d.label,rawConfidence:d.confidence,
        review:d.review || label!==d.label || confidence<.5, interpolated:false})
      previous = {box,index:d.index,time:d.time}
    }
  }
  return output
}

// Native playback can be much faster than inference. Blend only matched boxes.
export function boxesAt(frames, index, time) {
  const frame = frames[index]
  const next = frames[index+1]
  if (!next || time <= frame.time) return frame.detections
  const t = Math.min(1,(time-frame.time)/(next.time-frame.time))
  const byId = new Map(next.detections.map(d => [d.track,d]))
  return frame.detections.flatMap(d => {
    const other = byId.get(d.track)
    if (!other) return t < .5 ? [d] : []
    return [{...d,box:mix(d.box,other.box,t)}]
  })
}

export function liveTracker() {
  let tracks = [], id=0
  return (detections, time) => {
    tracks = tracks.filter(t => time-t.at(-1).time < 1.2)
    const matches = associate(tracks,detections,time,3)
    for (const d of detections) {
      let track = matches.get(d)
      if (!track) {
        track = []
        tracks.push(track)
      }
      const last = track.at(-1)
      const evidence = (last?.evidence || 0)*.68 + (d.label ? -1 : 1)*d.confidence
      const label = Number(evidence < 0)
      const box = last ? mix(last.box,d.box,.78) : d.box
      track.push({...d,label,box,time,evidence,track:last?.track ?? ++id,review:d.review || label!==d.label})
      if (track.length>5) track.shift()
    }
    return tracks.map(t=>t.at(-1)).filter(d => time-d.time<=.4)
      .map(d => ({...d,review:d.review || d.time!==time,interpolated:d.time!==time}))
  }
}
