"""Prepare an isolated read-only web copy from the verified offline viewer."""

import gzip
import json
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("Usage: python web/build.py viewer.html site")
inp = Path(sys.argv[1])
out = Path(sys.argv[2]) / "web"
content = inp.read_text(encoding="utf-8-sig").encode("utf-8")
prefix, rest = content.decode().split('<script id="payload" type="application/json">', 1)
payload, suffix = rest.split("</script>", 1)
data = json.loads(payload)
items = data["records"]
images = data["images"]
assert len(items) == 110 and len(images) == 540


def write(name, p):
    if not isinstance(p, str):
        p = json.dumps(p, ensure_ascii=False, separators=(",", ":"))
    path = out / name
    path.write_bytes(gzip.compress(p.encode("utf8"), compresslevel=4, mtime=0))
    path.chmod(0o640)


header = prefix[prefix.index("<header>") :]
start = prefix[: prefix.index("<header>")]
start = start.replace(
    "default-src 'none';",
    "default-src 'none'; connect-src 'self'; base-uri 'none'; form-action 'none';",
)
start = start.replace(
    "</style>",
    """
#gate{margin:14vh auto;max-width:460px;padding:24px}
#gate form{background:#fff;padding:28px;border:1px solid #c4dad5;border-radius:14px;box-shadow:0 12px 35px #1c444212}
#gate p{margin:12px 0;color:#426664}
#gate input,#gate button{width:100%;margin-top:8px}
#loading{padding:70px 12px;text-align:center}
#retry{margin:10px}
</style>""",
)
start += """
<div id="gate"><form id="unlock"><h2>影像标注浏览</h2><p id="msg">请使用完整的专属链接，或输入访问码。</p>
<input id="key" type="password" aria-label="访问码" autocomplete="off" placeholder="访问码">
<button type="submit" class="action" id="enter">打开标注页</button></form></div>
<div id="ui" hidden>"""
header = header.replace(
    '<div id="result">',
    '<div id="loading" hidden><span id="progress">正在加载本组影像…</span><button id="retry" hidden>重试</button></div><div id="result">',
)
suffix = suffix.replace(
    "const $=id=>document.getElementById(id),{records,images}=JSON.parse($('payload').textContent);\n$('payload').remove();",
    """
const $=id=>document.getElementById(id), images={};
let records=[],access='',generation=0,controller=null;
async function getJSON(path,signal){
 const result=await fetch(path,{headers:{'X-Viewer-Key':access},cache:'no-store',credentials:'omit',signal});
 if(!result.ok)throw new Error(String(result.status));
 return await result.json();
}
async function start(key){
 if(!/^[\\w-]{32,64}$/.test(key)){$('msg').textContent='请使用完整链接或有效的访问码。';return}
 $('msg').textContent='正在载入标注清单…';$('enter').disabled=true;access=key;
 try{
   records=await getJSON('/api/records',AbortSignal.timeout(20000));
   if(!Array.isArray(records)||records.length!==110)throw new Error('invalid');
   $('key').value='';$('gate').hidden=true;$('ui').hidden=false;filter();
 }catch(e){$('msg').textContent=e.message==='403'?'访问码无效，请核对专属链接。':'服务连接失败，请刷新后重试。';}
 finally{$('enter').disabled=false;}
}
$('unlock').onsubmit=e=>{e.preventDefault();let k=$('key').value.trim().split('#').pop();if(/^[\\w-]{32,64}$/.test(k))history.replaceState(null,'','#'+k);start(k)};
window.addEventListener('hashchange',()=>location.reload());
$('retry').onclick=()=>show(i);
""",
)
suffix = suffix.replace(
    "function show(j){",
    """async function show(j){
 const request=++generation;
 if(controller)controller.abort();
 controller=new AbortController();
 $('loading').hidden=true;""",
)
suffix = suffix.replace(
    " const r=list[i],sel=r.choice;",
    """ const r=list[i],sel=r.choice;
 if(!images[r.candidates.A.file]){
   $('loading').hidden=false;$('result').hidden=true;$('retry').hidden=true;
   $('progress').textContent='正在加载本组影像…';
   const ctl=controller,timeout=setTimeout(()=>ctl.abort(),20000);
   try{
     const block=await getJSON('/api/tiles/'+r.seq,ctl.signal);
     if(request!==generation)return;
     if(![r.query,...Object.values(r.candidates)].every(x=>block[x.file]))throw new Error('missing tiles');
     Object.assign(images,block);
   }catch(e){
     if(request===generation){$('progress').textContent='本组影像加载失败。';$('retry').hidden=false;}
     return;
   }finally{clearTimeout(timeout)}
   $('loading').hidden=true;$('result').hidden=false;
 }""",
)
suffix = suffix.replace(
    "\nfilter();\n</script>",
    "\nif(location.hash.length>1)start(location.hash.slice(1));\n</script>",
)
page = start + header + "</div>" + suffix
assert "JSON.parse" not in page and "async function show" in page and "start(location.hash" in page
assert all(
    word not in page for word in ["derived/", "true_option", "EPSG:", "data:image/jpeg;base64,/9j/"]
)
out.mkdir(mode=0o750, parents=True, exist_ok=False)
for j, r in enumerate(items):
    r["seq"] = j
    fs = [v["file"] for v in [r["query"], *r["candidates"].values()]]
    assert len(set(fs)) == 5
    write(f"p{j}.gz", {f: images[f] for f in fs})
write("records.gz", items)
write("index.gz", page)
# Generated page contains no inline image payload.
print(
    "web copy ready",
    len(items),
    "sets",
    len(images),
    "images",
    sum(p.stat().st_size for p in out.glob("*.gz")),
    "bytes",
)
