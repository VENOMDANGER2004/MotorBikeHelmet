// Exercise the low-memory paths without relying on hardware video frame transfer.
import {chromium} from 'playwright'
import {existsSync} from 'node:fs'
import assert from 'node:assert/strict'

const url=process.env.BASE_URL || 'http://localhost:4173/'
const browser=await chromium.launch({executablePath:process.env.CHROMIUM || (existsSync('/usr/bin/chromium')?'/usr/bin/chromium':undefined)})
const page=await browser.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true,deviceScaleFactor:2})
const button=name=>page.getByRole('button',{name,exact:true})
const requests=[]
const errors=[]
page.on('request',r=>requests.push(r.url()))
page.on('pageerror',err=>errors.push(err.message))
try {
  await page.addInitScript(()=>{
    window.createImageBitmap=()=>{throw Error('Unavailable on this device')}
  })
  await page.goto(url)
  await page.waitForTimeout(1100)
  assert(requests.some(u=>u.endsWith('/rider-small.webp')))
  assert(!requests.some(u=>u.endsWith('/rider.webp') || /\.mp4|\.onnx|poster\.webp|\.wasm/.test(u)))
  assert.equal(await page.evaluate(()=>scrollY),0)
  await page.goto(url+'#detector')
  await page.route('**/*.onnx',route=>route.abort())
  await button('Analyze clip').click()
  await button('Play analysis').click()
  await page.waitForFunction(()=>document.querySelector('#detector video').currentTime>.5)
  await button('Pause replay').click()
  await button('Reset').click()
  await button('No-helmet clip').click()
  await button('Play analysis').waitFor()
  assert(!requests.some(u=>u.endsWith('.onnx')))
  await button('Reset').click()
  console.log('Mobile startup and sample analysis without model access passed')
  const picker=page.locator('input[accept^=video]')
  await picker.setInputFiles({name:'broken.mp4',mimeType:'video/mp4',buffer:Buffer.from('bad data')})
  await page.getByRole('alert').waitFor()
  assert.match(await page.getByRole('alert').innerText(),/decoded/)
  await button('Reset').click()
  await picker.setInputFiles('public/traffic.webm')
  await page.getByRole('alert').waitFor({timeout:120000})
  assert.match(await page.getByRole('alert').innerText(),/detector/)
  await page.unroute('**/*.onnx')
  await button('Retry').click()
  await button('Play analysis').waitFor({timeout:180000})
  await button('Reset').click()
  assert.deepEqual(errors,[])
  console.log('File error, model failure and retry with canvas frame reading passed')
} finally {await browser.close()}
