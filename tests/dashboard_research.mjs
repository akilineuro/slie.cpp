// Exercise the shipped Research tab renderer with validated fixture fields.
import {readFileSync} from 'node:fs'
import {runInNewContext} from 'node:vm'
import assert from 'node:assert/strict'

const page = readFileSync(new URL('../python/slie_cpp/dashboard.html',import.meta.url),'utf8')
const source = page.split('<script>')[1].split('async function refresh()')[0]
const elements = new Map()
const document = {
  getElementById(id) {
    if(id==='chart') return null
    if(!elements.has(id)) elements.set(id,{})
    return elements.get(id)
  },
  querySelector:()=>({style:{}}),
  querySelectorAll:()=>[]
}
const candidate = {
  adapter:'a'.repeat(64),parent:'b'.repeat(64),rank:28,steps:24,
  targets:115,protected:894,initial:.68,final:.60,seconds:40,gate:false,
  teacher:{tokens:115,openings:16,hits:87,opening_hits:8,nll:.60,opening_nll:1.31},
  panels:{scope_free:{total:64,before:31,gains:2,losses:3,parent_both:2,whole:10,
                      term:20,both:2,swaps:18,unsupported:3}}
}
const research = process.argv[2] ? JSON.parse(readFileSync(process.argv[2],'utf8')) :
  {candidates:[{...candidate,variant:'opening',seed:0},{...candidate,variant:'continuation',seed:202}]}
const input = {model:'test',total:{failed:0},workers:[],research:{...research,at:1}}
runInNewContext(source+'\ntab=4;data=input;render()', {document,input})
assert.equal(elements.get('research').hidden,false)
const html = elements.get('content').innerHTML
for(const c of research.candidates) {
  const name = ({opening:'Opening token',continuation:'Full suffix',distilled:'Verified retry',first:'First error',later:'First + later errors',prefix:'Operation prefix'})[c.variant]
  assert.ok(html.includes(name+' · seed '+c.seed))
  assert.ok(html.includes(c.adapter))
}
if(research.candidates.some(c=>c.teacher))assert.ok(html.includes('Verified token predictions'))
if(research.candidates.some(c=>c.corrections))assert.ok(html.includes('Learning from verified retries'))
for(const title of ['Multiplication scope','Answer changes','Candidate fits'])
  assert.ok(html.includes(title))
assert.doesNotMatch(html,/undefined|NaN/)

elements.set('series',{selectedOptions:[{textContent:'Output rate'}]})
const stats = {completed:96,retried:82,extra_attempts:82,repaired:13,extra_tokens:615,samples:96,ready_ms:977}
runInNewContext(source+'\ntab=0;data=input;render()', {document,input:{...input,verified_retries:stats}})
const overview = elements.get('content').innerHTML
assert.ok(overview.includes('Verified replacements</dt><dd>13</dd>'))
assert.ok(overview.includes('Original kept after retry</dt><dd>69</dd>'))
runInNewContext(source+'\ntab=0;data=input;render()', {document,input})
assert.ok(!elements.get('content').innerHTML.includes('Verified replacements'))
