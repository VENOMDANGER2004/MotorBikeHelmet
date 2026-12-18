import weights from './trackWeights.json' with {type:'json'}

// Match the video training features in evaluation/tracks.py. The distance uses
// the mean head diameter, keeping the model independent of video resolution.
export function linkScore(a,b) {
  const [x,y,r,d]=a.box
  const [u,v,s,t]=b.box
  const scale=Math.max(1,(r-x+d-y+s-u+t-v)/4)
  const features=[
    1, Math.min(8,Math.hypot(x+r-u-s,y+d-v-t)/(2*scale)),
    Math.abs(Math.log(Math.max(1,r-x)/Math.max(1,s-u))),
    Math.abs(Math.log(Math.max(1,d-y)/Math.max(1,t-v))),
    Math.abs(a.helmetScore-b.helmetScore)
  ]
  return features.reduce((score,f,i)=>score+f*weights[i],0)
}

export function assignTracks(previous,current,counter) {
  const pairs=[]
  for(const a of previous) {
    for(const b of current) {
      const score=linkScore(a,b)
      if(score>=0) pairs.push({a,b,score})
    }
  }
  const taken=new Set(), matches=new Map()
  for(const {a,b} of pairs.sort((x,y)=>y.score-x.score)) {
    if(taken.has(a) || matches.has(b)) continue
    taken.add(a)
    matches.set(b,a)
  }
  const detections=current.map(d=>{
    const match=matches.get(d)
    return {...d,track:match?.track??counter++,review:d.review || Boolean(match && d.label!==match.label)}
  })
  return {detections,counter}
}
