import csv,json,zipfile,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
data=list(csv.DictReader(open('three_summary.csv',encoding='utf-8-sig')))
doc="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MatX · 电网稀疏乘法</title>
<style>*{box-sizing:border-box}body{background:#f4f6f9;color:#152943;font:15px/1.65 system-ui;margin:0}main{max-width:1150px;margin:auto;padding:3vw}header{background:#102943;color:white;padding:25px 32px;border-radius:15px}small,header p{color:#bce2de}section,nav{background:white;border-radius:14px;padding:20px;margin-top:16px;overflow:auto}h1,h2,p{margin:6px 0}h2{font-size:19px}select,input{padding:8px;border:1px solid #adc3d4;border-radius:6px;background:white;color:#123;font:inherit;margin:5px}input{width:92px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #e3eaf1}th{font-size:13px;color:#62758a}td:first-child,th:first-child{text-align:left}b{color:#007561}.bar{display:grid;grid-template-columns:118px auto 100px;align-items:center;margin:10px 0}.bar i{height:16px;min-width:2px;border-radius:3px}.bar span{text-align:right}footer{padding:20px 0;color:#53677d}a{color:#09665f}</style>
<main><header><small>MATX   /   00ad475   ·   SPGEMM   /   A²</small><h1>电网稀疏矩阵乘法</h1><p>6 个矩阵 · 3 种后端 · 2 种索引宽度 · 每组 21 次计时的中位数</p></header>
<nav><select id="g"><option>ACTIVSg70k</option><option>13659pegase</option><option>9241pegase</option></select><select id="m"><option value="J">Jacobian</option><option value="Y">Ybus</option></select><select id="w"><option>i4</option><option>i8</option></select><select id="t"><option value="8">8 线程上限</option><option value="1">单线程</option></select>迭代次数<input id="k" type="number" min="1" max="100000" value="10"><p id="shape"></p></nav>
<section><h2>固定结构 · 各后端累计耗时估算</h2><div id="bars"></div><div id="steps"></div><p>累计时间为准备时间加每步换值和计算。Native 复用乘积位置，AOCL 重复 finalize，GraphBLAS 复用输入结构数组和输出句柄并等待计算完成。结果保留各自格式。</p></section>
<section><h2>MatX 公开接口 · 毫秒</h2><div id="pub"></div><p>普通乘法与重建强制选择表中后端，含 MatX 结果适配。自动分派在这些输入均选 Native。三种构建中的公开计划均执行 Native，纯数值计时不含换值拷贝。</p></section>
<section><h2>最大相对误差</h2><div id="err"></div><p>前两项使用 8 列探针，包含应用乘积的舍入。后两项逐项核对两组输入与 long double 参考结果。</p></section>
<section><h2>当前位宽与线程上限下的全部矩阵 · 毫秒</h2><div id="allrows"></div></section>
<footer>Intel i7-14700K · Windows x64 · GCC 16.1 · AOCL i4 静态 / i8 动态 · GraphBLAS 直接测试使用 64 位 CSR 打包接口<br><a href="three_method.md">测试方法</a>　<a href="three_summary.csv">明细表</a>　<a href="three_quartiles.csv">耗时分布</a></footer>
<script>
const data=__DATA__,el=id=>document.getElementById(id),v=id=>el(id).value,ms=x=>Number(x).toFixed(3),exp=x=>Number(x).toExponential(3)
function table(id,cols,rows){el(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function refresh(){
 const filter=data.filter(x=>x.width==v('w')&&x.threads==v('t')),r=filter.filter(x=>x.case==v('g')&&x.matrix==v('m')),steps=Math.min(100000,Math.max(1,Math.round(+v('k')||1))),total=x=>+x.setup+steps*x.step,max=Math.max(...r.map(total))
 el('shape').textContent=r[0].n+' 阶 · '+r[0].nnz+' 个非零元 · '+steps+' 步'
 el('bars').innerHTML=r.map((x,i)=>'<div class="bar">'+x.backend+'<i style="background:'+['#098579','#c67e31','#557cb4'][i]+';width:'+100*total(x)/max+'%"></i><span>'+ms(total(x))+' ms</span></div>').join('')
 table('steps',['后端','准备 ms','每步 ms','累计 ms','累计 / Native'],r.map(x=>[x.backend,ms(x.setup),ms(x.step),ms(total(x)),(total(x)/total(r[0])).toFixed(2)+'×']))
 table('pub',['构建','普通乘法','换值重建','计划分析','计划纯数值'],r.map(x=>[x.backend,...['product','rebuild','analyze','numeric'].map(k=>ms(x[k]))]))
 table('err',['后端','普通乘法','换值重建','公共计划','后端复用'],r.map(x=>[x.backend,...['tri_product_err','tri_rebuild_err','plan_full_err','step_full_err'].map(k=>exp(x[k]))]))
 table('allrows',['算例','普通 N','普通 A','普通 G','每步 N','每步 A','每步 G'],filter.slice(0,6).map(x=>{let a=filter.filter(y=>y.case==x.case&&y.matrix==x.matrix);return [x.case+' '+x.matrix,...['product','step'].flatMap(k=>a.map(y=>ms(y[k])))]}))
}
document.querySelectorAll('select,input').forEach(x=>x.oninput=refresh);refresh()
</script></main></html>"""
Path('three.html').write_text(doc.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
with zipfile.ZipFile('MatX-Three-SpGEMM.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['three.html','three_method.md','method.md','prepare.py','matrices.json','tri.cpp','tri.py','fixed.cpp','fixed.py','three_summary.py','three_report.py','three_summary.csv','three_samples.csv','three_accuracy.csv','three_quartiles.csv']:z.write(name)
 for tag in ['tri','fix']:
  for path in Path('.').glob(tag+'R[012]*.*'):z.write(path)
