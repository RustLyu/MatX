import csv,json,zipfile,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
data=list(csv.DictReader(open('four_summary.csv',encoding='utf-8-sig')))
doc="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MatX · 电网稀疏乘法</title>
<style>*{box-sizing:border-box}body{background:#f4f6f9;color:#152943;font:15px/1.65 system-ui;margin:0}main{max-width:1150px;margin:auto;padding:3vw}header{background:#102943;color:white;padding:25px 32px;border-radius:15px}small,header p{color:#bce2de}section,nav{background:white;border-radius:14px;padding:20px;margin-top:16px;overflow:auto}h1,h2,p{margin:6px 0}h2{font-size:19px}select,input{padding:8px;border:1px solid #adc3d4;border-radius:6px;background:white;color:#123;font:inherit;margin:5px}input{width:92px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #e3eaf1}th{font-size:13px;color:#62758a}td:first-child,th:first-child{text-align:left}b{color:#007561}.bar{display:grid;grid-template-columns:118px auto 100px;align-items:center;margin:10px 0}.bar i{height:16px;min-width:2px;border-radius:3px}.bar span{text-align:right}footer{padding:20px 0;color:#53677d}a{color:#09665f}</style>
<main><header><small>MATX   /   5a7fd60 → 工作区   ·   SPGEMM   /   A²</small><h1>SpGEMM 优化前后对比</h1><p>6 个矩阵 · 3 种后端 · 2 种索引宽度 · 每组 15 次计时的中位数</p></header>
<nav><select id="g"><option>ACTIVSg70k</option><option>13659pegase</option><option>9241pegase</option></select><select id="m"><option value="J">Jacobian</option><option value="Y">Ybus</option></select><select id="w"><option>i4</option><option>i8</option></select><select id="t"><option value="8">8 线程上限</option><option value="1">单线程</option></select>迭代次数<input id="k" type="number" min="1" max="100000" value="10"><p id="shape"></p></nav>
<section><h2>固定结构 · 重复换值累计时间估算</h2><div id="bars"></div><div id="steps"></div><p>旧版每步更新 COO、重新压缩并计算。新版按一次分析和指定次数的直接 CSR 换值估算，未计首次分配输出。纯数值接口在两版中均直接读取值数组。</p></section>
<section><h2>普通乘法与换值重建 · ms</h2><div id="pub"></div><p>强制选择对应后端，含 MatX 结果适配。加速比为优化前耗时除以优化后耗时，低于 1 表示本次变慢。</p></section>
<section><h2>内存 · MiB</h2><div id="mem"></div><p>工作集峰值包括进程、输入和临时空间，采集至普通乘法或计划分析完成。计划数组按已分配容量统计，已包含在进程内存中。</p></section>
<section><h2>最大相对误差</h2><div id="err"></div><p>普通乘法与直接换值使用 8 列探针。纯数值计算逐项检查两组输入的所有输出位置。</p></section>
<section><h2>同一位宽及线程上限的 6 个算例</h2><div id="allrows"></div></section>
<footer>i7-14700K · Windows x64 · Release · 3 轮交错运行<br><a href="four_method.md">测试方法</a>　<a href="four_summary.csv">明细</a>　<a href="four_memory.csv">内存原始记录</a>　<a href="four_quartiles.csv">计时分布</a></footer>
<script>
const data=__DATA__,el=id=>document.getElementById(id),v=id=>el(id).value,ms=x=>Number(x).toFixed(3),exp=x=>Number(x).toExponential(3),pct=x=>Number(x).toFixed(1)+'%',gain=x=>Number(x).toFixed(2)+'×'
function table(id,cols,rows){el(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}

function refresh(){
 let a=data.filter(x=>x.width==v('w')&&x.threads==v('t')),all=a.filter(x=>x.grid==v('g')&&x.matrix==v('m')),r=all.slice(0,3),p=all[3],k=Math.min(100000,Math.max(1,Math.round(+v('k')||1))),tot=[k*r[0].before_rebuild,+p.after_analyze+k*p.after_direct]
 el('shape').textContent=p.n+' 阶 · '+p.nnz+' 个非零元 · '+k+' 步 · 估算加速 '+gain(tot[0]/tot[1])
 el('bars').innerHTML=tot.map((x,i)=>'<div class="bar">'+['旧版重建','新版直接换值'][i]+'<i style="background:'+['#557cb4','#098579'][i]+';width:'+100*x/Math.max(...tot)+'%"></i><span>'+ms(x)+' ms</span></div>').join('')
 table('steps',['阶段','旧版 ms','新版 ms','加速比'],[['结构分析',ms(p.before_analyze),ms(p.after_analyze),gain(p.analyze_speedup)],['纯数值',ms(p.before_numeric),ms(p.after_numeric),gain(p.numeric_speedup)],['换值并输出 CSR',ms(r[0].before_rebuild),ms(p.after_direct),gain(p.direct_gain)]])
 table('pub',['后端','旧乘法','新乘法','加速比','旧重建','新重建','加速比'],r.map(x=>[x.backend,ms(x.before_product),ms(x.after_product),gain(x.product_speedup),ms(x.before_rebuild),ms(x.after_rebuild),gain(x.rebuild_speedup)]))
 table('mem',['项目','旧版','新版','降幅'],[...all.map(x=>[x.backend+' 峰值',ms(x.before_rss),ms(x.after_rss),pct(x.rss_saved_pct)]),['计划数组',ms(p.before_capacity),ms(p.after_capacity),pct(p.capacity_saved_pct)]])
 table('err',['项目','旧版','新版'],[...r.map(x=>[x.backend,exp(x.before_product_err),exp(x.after_product_err)]),['纯数值',exp(Math.max(p.before_full_err,p.before_full_alt_err)),exp(Math.max(p.after_full_err,p.after_full_alt_err))],['换值输出 CSR',exp(r[0].before_rebuild_err),exp(p.after_direct_alt_err)]])
 table('allrows',['算例','分析加速','纯数值加速','计划容量降幅','AOCL 乘法加速','GraphBLAS 乘法加速'],a.filter(x=>x.backend=='Plan').map(x=>{let b=a.filter(y=>y.grid==x.grid&&y.matrix==x.matrix);return [x.grid+' '+x.matrix,gain(x.analyze_speedup),gain(x.numeric_speedup),pct(x.capacity_saved_pct),gain(b[2].product_speedup),gain(b[1].product_speedup)]}))
}
document.querySelectorAll('select,input').forEach(x=>x.oninput=refresh);refresh()
</script></main></html>"""
Path('four.html').write_text(doc.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
with zipfile.ZipFile('MatX-Four-SpGEMM.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['four.html','ycheck.py','four_ycheck.csv','four_method.md','three_method.md','method.md','prepare.py','matrices.json','opt.cpp','opt.py','four_summary.py','four_report.py','four_summary.csv','four_samples.csv','four_memory.csv','four_accuracy.csv','four_quartiles.csv']:z.write(name)
 for folder,roles in [('before4','NGA'),('after4','NGA'),('prior4','P'),('plans4','P')]:
  if not Path('prior4').is_dir():
   if roles=='P':continue
   roles+='P'
  for path in Path(folder).glob('i[48]['+roles+'][18][012][0-5].*'):
   if path.suffix in ['.log','.csv']:z.write(path,('before4' if folder=='prior4' else 'after4' if folder=='plans4' else folder)+'/'+path.name)
