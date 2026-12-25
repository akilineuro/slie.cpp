import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {runInNewContext} from 'node:vm'
const page=readFileSync(process.argv[2],'utf8')
const nodes=new Map()
const element=()=>({style:{},children:[],append(...items){this.children.push(...items)}})
const get=id=>{
 if(!nodes.has(id))nodes.set(id,element())
 return nodes.get(id)
}
const document={getElementById:get,createElement:element}
get('seed').value='101'
runInNewContext(page.split('<script>')[1].split('</script>')[0],{document})
const boxes=get('switches').children.map(label=>label.children[0])
assert.equal(boxes.length,4)
for (const seed of ['101','202']){
 get('seed').value=seed;get('seed').onchange()
 assert.equal(get('gap').textContent,seed==='101'?'-0.844 logits':'-0.311 logits')
 assert.equal(get('answer').textContent,seed==='101'?'return (books + folders) * 3':'return 3 * (books + folders)')
 assert.equal(get('layers').innerHTML.match(/<tr>/g).length,25)
 get('parent').onclick()
 assert.equal(get('gap').textContent,'+8.989 logits')
 get('minimal').onclick()
 assert.equal(boxes.reduce((s,b,i)=>s+(b.checked?1<<i:0),0),seed==='101'?5:7)
 for(let i=0;i<16;i++){
  boxes.forEach((b,j)=>b.checked=!!(i&(1<<j)))
  boxes[0].onchange()
  const failing=seed==='101'?(i&5)===5:(i&7)===7
  assert.equal(get('gap').className,failing?'score bad':'score good')
 }
}
console.log('Both seeds and all 32 measured combinations passed')
