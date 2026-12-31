import csv,json,zipfile,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
data=[list(csv.DictReader(open('pone_'+n+'.csv',encoding='utf-8-sig'))) for n in ['summary','tail']]
doc="""<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MatX · 电网稀疏乘法</title>
<style>*{box-sizing:border-box}body{background:#f4f6f9;color:#152943;font:15px/1.65 system-ui;margin:0}main{max-width:1150px;margin:auto;padding:3vw}header{background:#102943;color:white;padding:25px 32px;border-radius:15px}small,header p{color:#bce2de}section,nav{background:white;border-radius:14px;padding:20px;margin-top:16px;overflow:auto}h1,h2,p{margin:6px 0}h2{font-size:19px}select,input{padding:8px;border:1px solid #adc3d4;border-radius:6px;background:white;color:#123;font:inherit;margin:5px}input{width:92px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;border-bottom:1px solid #e3eaf1}th{font-size:13px;color:#62758a}td:first-child,th:first-child{text-align:left}b{color:#007561}.bar{display:grid;grid-template-columns:118px auto 100px;align-items:center;margin:10px 0}.bar i{height:16px;min-width:2px;border-radius:3px}.bar span{text-align:right}footer{padding:20px 0;color:#53677d}a{color:#09665f}</style>
<main><header><small>MATX   /   4f6890d → P1   ·   SPGEMM   /   A²</small><h1>Native SpGEMM · 优化前后</h1><p>普通乘法与固定结构 · 双精度 · 6 个电网矩阵 · 两种索引宽度</p></header>
<nav><select id="g"><option>ACTIVSg70k</option><option>13659pegase</option><option>9241pegase</option></select><select id="m"><option value="J">Jacobian</option><option value="Y">Ybus</option></select><select id="w"><option>i4</option><option>i8</option></select><select id="t"><option value="8">8 线程上限</option><option value="1">单线程</option></select><p id="shape"></p></nav>
<section><h2>运行时间 · μs</h2><div id="timing"></div><p>加速比为旧版中位耗时除以新版中位耗时。每批 4 个独立乘积，两版均共享并行区域。纯数值单次调用另计。</p></section>
<section><h2>内存占用 · MiB</h2><div id="mem"></div><p>工作集为独立进程峰值。保留工作区容量已计入进程内存，显式释放后返回零。计划容量含预先保存的分区边界。</p></section>
<section><h2>同一电网的复数 Ybus · 8 线程上限</h2><p>本节随电网和位宽切换，独立于上方的矩阵类型和线程选择。</p><h3>连续调用 · 每项 1806 次</h3><div id="bars"></div><div id="hot"></div><h3>间隔调用 · 每项 66 次</h3><div id="gap"></div><p>条形为连续调用的 P99。MAD 为相对中位数的绝对偏差中位数，反映典型波动。间隔组每次计时前请求休眠 12 ms，休眠时间不计入样本。超过 1 ms 的次数用于横向比较。间隔组 P99 接近最大值。</p></section>
<section><h2>最大相对误差</h2><div id="err"></div><p>普通乘法用 8 列探针检查。计划另对全部输出逐项比较 long double 参考。批量 4 个输出逐字节对照单次计算。</p></section>
<section><h2>当前位宽和线程上限 · 六算例加速比</h2><div id="allrows"></div></section>
<section><h2>70k i8 · 自动调度追加复测</h2><p>主测新版的 77 次超过 1 ms 全在同一轮。另做 20 轮交替复测，每版连续调用 6020 次，P50 从 559.4 到 564.7 μs，P99 从 2412.6 到 835.0 μs，超过 1 ms 从 142 到 16 次。两组 P99 变化方向相反，长尾改善没有稳定复现。<a href="pone_paired.csv">逐轮数据</a></p></section><footer>Windows x64 · Intel i7-14700K · GCC 16.1 · Native / Release<br><a href="pone_method.md">测试方法</a>　<a href="pone_summary.csv">主测试</a>　<a href="pone_tail.csv">尾延迟</a>　<a href="pone_memory.csv">内存</a>　<a href="pone_accuracy.csv">精度</a></footer>
<script>
const [data,tail]=__DATA__,el=id=>document.getElementById(id),v=id=>el(id).value,fmt=x=>Number(x).toFixed(2),exp=x=>Number(x).toExponential(3),gain=x=>fmt(x)+'×'
function table(id,cols,rows){el(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}

function refresh(){
 const set=data.filter(d=>d.width==v('w')&&d.cap==v('t')),d=set.find(x=>x.case==v('g')&&x.kind==v('m')),labels={old:'旧版自动',auto:'新版自动',oldpin:'旧版绑核',scoped:'新版绑核'}
 el('shape').textContent='样本中位数 · '+d.case+' / '+d.kind+' / '+d.width+' · '+d.cap+' 线程上限'
 table('timing',['项目','旧版 P50','新版 P50','加速比','旧版 P95','新版 P95'],Object.entries({product:'普通乘法',analyze:'结构分析',hot:'纯数值',batch4:'4 个乘积总计'}).map(([k,n])=>[n,fmt(d['old_'+k+'_p50']),fmt(d['new_'+k+'_p50']),gain(d[k+'_gain']),fmt(d['old_'+k+'_p95']),fmt(d['new_'+k+'_p95'])]))
 table('mem',['阶段','旧版','新版','变化量'],Object.entries({product:'普通乘法峰值',numeric:'纯数值峰值',batch:'批量峰值',plan:'计划容量',cache:'保留工作区'}).map(([k,n])=>{let a=+d['old_'+k+'_MiB'],b=+d['new_'+k+'_MiB'];return [n,a.toFixed(4),b.toFixed(4),(b-a).toFixed(4)]}))
 for(let op of ['hot','gap']){
 let r=tail.filter(x=>x.width==v('w')&&x.case==v('g')&&x.op==op)
 table(op,['策略','P50 μs','P95 μs','P99 μs','最大 μs','MAD μs','P99 / P50','超过 1 ms','各轮 P50 范围 μs','最差轮 P99 μs'],r.map(x=>[labels[x.policy],fmt(x.p50),fmt(x.p95),fmt(x.p99),fmt(x.peak),fmt(x.mad),gain(x.p99_to_p50),x.over1ms,fmt(x.round_p50_min)+'–'+fmt(x.round_p50_max),fmt(x.round_p99_max)]))
 if(op=='hot')el('bars').innerHTML=r.map((x,i)=>'<div class="bar">'+labels[x.policy]+'<i style="background:'+['#69819f','#088777','#3971c1','#c67e31'][i]+';width:'+100*x.p99/Math.max(...r.map(u=>+u.p99))+'%"></i><span>'+fmt(x.p99)+'</span></div>').join('')
 }
 table('err',['验证','旧版','新版'],Object.entries({product:'普通乘法',numeric:'纯数值探针',full:'逐项原值',full_alt:'逐项扰动值'}).map(([k,n])=>[n,exp(d['old_'+k+'_err']),exp(d['new_'+k+'_err'])]))
 table('allrows',['矩阵','普通乘法','结构分析','纯数值','批量 4 个'],set.map(x=>[x.case+' '+x.kind,...['product','analyze','hot','batch4'].map(k=>gain(x[k+'_gain']))]))
}
document.querySelectorAll('select').forEach(x=>x.oninput=refresh);refresh()
</script></main></html>"""
Path('pone.html').write_text(doc.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
with zipfile.ZipFile('MatX-SpGEMM-P1.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in ['pone.html','pone_method.md','method.md','prepare.py','matrices.json','pone.cpp','pone.py','pone_summary.py','pone_report.py','pone_summary.csv','pone_memory.csv','pone_tail.csv','pone_accuracy.csv','pone_runs.csv']:z.write(name)
 for folder in ['p1old','p1new']:
  for path in Path(folder).glob('i[48]_*.csv'):
   z.write(path);z.write(path.with_suffix('.log'))

 z.write('pone_paired.py')
 z.write('pone_paired.csv')
 for path in Path('paired').glob('*_p1*.csv'):z.write(path)
