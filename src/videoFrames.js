import { SIZE } from './detection.js'

// Read the decoded video on the main thread. Android hardware-decoded frames
// aren't always transferable as ImageBitmaps. Only one 640² RGBA buffer is
// in flight per inference, even for 4K inputs and tiled scans.
export function frameReader() {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = SIZE
  const ctx = canvas.getContext('2d', {willReadFrequently:true, alpha:false})
  if (!ctx) throw Error('Canvas unavailable')
  ctx.imageSmoothingQuality = 'high'
  return (player, region) => {
    const [left,top,width,height] = region
    const scale = SIZE/Math.max(width,height)
    const w = Math.max(1,Math.round(width*scale)), h = Math.max(1,Math.round(height*scale))
    const x = Math.floor((SIZE-w)/2), y = Math.floor((SIZE-h)/2)
    ctx.fillStyle = '#727272'
    ctx.fillRect(0,0,SIZE,SIZE)
    ctx.drawImage(player,left,top,width,height,x,y,w,h)
    return {pixels:ctx.getImageData(0,0,SIZE,SIZE).data, shape:{x,y,w,h,width,height}}
  }
}

export function regions(width,height,detailed) {
  const areas = [[0,0,width,height]]
  if (detailed) {
    const dx = Math.round(width*.4), dy = Math.round(height*.4)
    for (const x of [0,dx]) for (const y of [0,dy]) areas.push([x,y,width-dx,height-dy])
  }
  return areas
}

export function place(rows, [x,y,w,h], tiled) {
  if (!tiled) return rows
  return rows.filter(({box:[l,t,r,b]}) =>
    (x ? l>=3 : r<=w-3) && (y ? t>=3 : b<=h-3)
  ).map(d => ({...d,box:d.box.map((v,i)=>v+(i%2 ? y : x))}))
}

export function unpackReplay({fps,frames},count=450) {
  if (fps!==30 || frames.length!==count) throw Error('Incomplete replay')
  return frames.map((rows,i)=>({
    time:i/fps,
    detections:rows.map(([track,label,score,x,y,r,b,rawLabel,rawScore,review])=>({
      track,label,trackLabel:label,confidence:score/100,box:[x,y,r,b],
      rawLabel,rawConfidence:rawScore===null ? null : rawScore/100,
      interpolated:rawLabel===null,review:Boolean(review)
    }))
  }))
}
