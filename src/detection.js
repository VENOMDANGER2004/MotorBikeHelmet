export const SIZE = 640
export const names = ['Helmet', 'No helmet']

export function overlap([x,y,r,d], [l,t,u,v]) {
  const intersection = Math.max(0,Math.min(r,u)-Math.max(x,l)) * Math.max(0,Math.min(d,v)-Math.max(y,t))
  return intersection / Math.max(1e-9,(r-x)*(d-y)+(u-l)*(v-t)-intersection)
}

export function decode(data, flipped, {x, y, w, h, width, height}) {
  const count = data.length / 6
  const proposals = []
  for (let i=0; i<count; i++) {
    const scores = [data[4*count+i], data[5*count+i]]
    const score = Math.max(...scores)
    if (score < 0.08) continue
    const cx = flipped ? SIZE-data[i] : data[i]
    const cy = data[count+i]
    const dx = data[2*count+i]/2
    const dy = data[3*count+i]/2
    proposals.push({ box: [cx-dx, cy-dy, cx+dx, cy+dy], scores, score })
  }
  proposals.sort((a,b) => b.score - a.score)
  const keep = []
  for (const item of proposals) {
    if (keep.every(d => overlap(item.box, d.box)<0.48)) keep.push(item)
    if (keep.length===100) break
  }
  return keep.map(d => ({
    ...d, box: d.box.map((v, i) => i%2
      ? Math.max(0, Math.min(height, (v-y)*height/h))
      : Math.max(0, Math.min(width, (v-x)*width/w)))
  }))
}

// Use one vote per view per head. Compare every candidate with the highest
// scoring box in its cluster so a chain of overlaps cannot span several heads.
export function clusters(groups) {
  const pending = groups.flatMap((group,i) => group.map(d => ({ ...d, i })))
    .sort((a,b) => b.score-a.score)
  const result = []
  for (const item of pending) {
    let best = null, highest = 0
    for (const group of result) {
      if (group.some(d => d.i===item.i)) continue
      const iou = overlap(group[0].box, item.box)
      if (iou>=0.42 && iou>highest) { highest=iou; best=group }
    }
    if (best) best.push(item)
    else result.push([item])
  }
  return result.map(group => {
    const weight = group.reduce((s,d) => s + d.score, 0)
    const box = group[0].box.map((_,i) => group.reduce((s,d) => s + d.box[i]*d.score, 0) / weight)
    return { box, group }
  }).filter(({box:[x,y,r,b]}) => r>x && b>y)
}

// Give YOLO11 four times the vote of the lightweight detector. Discount
// isolated proposals. The crop verifier is advisory and cannot relabel a box.
export function decide({box,group}, helmetProbability, total, threshold=0.20) {
  const weight = d => d.i>=2 ? 4 : 1
  const sum = group.reduce((s,d) => s + weight(d),0)
  const scores = [0,1].map(i => group.reduce((s,d) => s+weight(d)*d.scores[i],0)/sum)
  const label = Number(scores[1]>scores[0])
  const votes = group.filter(d => d.scores[label]===d.score).length
  const coverage = sum / (total===4 ? 10 : total)
  const confidence = scores[label]*(0.15+0.85*coverage)
  if (confidence<threshold) return null
  const disagreement = helmetProbability!==null && Number(helmetProbability<0.5)!==label
  return {box,label,confidence,review: votes<=total/2 || confidence<0.5 || disagreement}
}

// Correlated crops should only support a full-frame box once. Strong new
// candidates from a crop can enter independently, always marked for review.
export function mergeZoom(full, tiles) {
  const results = full.map(d=>({...d}))
  const used = new Set()
  for (const {box,score,scores} of tiles.flat().sort((a,b)=>b.score-a.score)) {
    const label = Number(scores[1]>scores[0])
    let best, highest = 0
    for (const item of results) {
      const iou = overlap(item.box,box)
      if (iou>highest) { highest=iou; best=item }
    }
    if (highest>=.35) {
      if (used.has(best)) continue
      if (best.label===label) best.confidence=Math.max(best.confidence,.75*best.confidence+.25*score)
      else best.review=true
    } else {
      best={box,label,confidence:.25*score,review:true}
      results.push(best)
    }
    used.add(best)
  }
  return results.filter(d=>d.confidence>=.20).sort((a,b)=>b.confidence-a.confidence)
}
