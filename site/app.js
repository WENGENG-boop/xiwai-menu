(function(){
  var $=function(id){return document.getElementById(id)}, WD='日一二三四五六';
  var MEALS=[['breakfast','早餐'],['lunch','中餐'],['dinner','晚餐']];
  var weeks=[], at=0, stamp='', pen;

  function el(tag,cls,text){var e=document.createElement(tag); if(cls) e.className=cls; if(text!=null) e.textContent=text; return e}
  function day(s){var p=s.split('-'); return new Date(+p[0],p[1]-1,+p[2])}
  function iso(d){return d.getFullYear()+'-'+('0'+(d.getMonth()+1)).slice(-2)+'-'+('0'+d.getDate()).slice(-2)}
  function monday(s){var d=day(s); d.setDate(d.getDate()-(d.getDay()+6)%7); return iso(d)}

  // 按自然周归组; 同一天出现在两篇里时以新文章为准
  function group(data){
    var days={}, by={};
    data.articles.slice().reverse().forEach(function(a){a.days.forEach(function(d){d.url=a.url; days[d.date]=d})});
    Object.keys(days).sort().forEach(function(k){(by[monday(k)]=by[monday(k)]||[]).push(days[k])});
    return Object.keys(by).sort().map(function(k){return {start:k,days:by[k]}});
  }

  function meal(d,key,name){
    var row=el('section','meal'), groups=d.meals[key];
    row.append(el('h3','',name));
    if(!groups){row.append(el('p','none','当天没有这一餐')); return row}
    if(!groups.length){row.append(el('p','none','海报上没有读到内容')); return row}
    var box=el('div','sets'+(groups.length===1?' one':''));
    groups.forEach(function(g){
      var s=el('div','set'), ul=el('ul',g.items.length>5?'long':'');
      if(g.set) s.append(el('b','',g.set+' 餐'));
      g.items.forEach(function(it){
        var li=el('li'), nm=el('span',it.unsure?'unsure':'',it.name); if(it.unsure) nm.title='识别把握偏低，请对照海报原图'; li.append(nm); if(it.note) li.append(el('small','',it.note)); ul.append(li);
      });
      s.append(ul); box.append(s);
    });
    row.append(box); return row;
  }

  function show(target){
    var w=weeks[at], main=$('main'), idx=$('index'), today=iso(new Date());
    main.textContent=''; idx.textContent='';
    w.days.forEach(function(d){
      var t=day(d.date), id='d'+d.date, label=(t.getMonth()+1)+'月'+t.getDate()+'日';
      var a=el('a','',label+' '); a.href='#'+id;
      a.append(el('span','wd',d.date===today?'今天':'周'+WD[t.getDay()])); idx.append(a);
      var s=el('article','day'), h=el('header'), p=el('a','poster','海报原图');
      s.id=id; h.append(el('h2','',label+' 周'+WD[t.getDay()]));
      p.href=d.poster; p.onclick=function(e){if(e.ctrlKey||e.metaKey||e.shiftKey) return; e.preventDefault(); zoom(d.poster,label)};
      h.append(p); s.append(h);
      var m=el('div','meals'); MEALS.forEach(function(x){m.append(meal(d,x[0],x[1]))});
      s.append(m); main.append(s);
    });
    $('older').disabled=at===0; $('newer').disabled=at===weeks.length-1;
    var go=target&&$('d'+target);
    scrollTo({top:go?go.offsetTop-(innerWidth<=820?112:0):0,behavior:'instant'});
    if(pen) pen.stop(); pen=redPen();
  }

  function zoom(src,label){
    var d=el('dialog'), i=el('img'); i.src=src; i.alt=label+'菜单海报';
    d.append(i); d.onclick=function(){d.close()}; d.onclose=function(){d.remove()};
    document.body.append(d); d.showModal();
  }

  // 侧边栏的红笔。静止时是当前日期旁的一支小箭头; 换日期时笔从箭头尾继续往外跑, 绕过文字,
  // 落成下一支箭头, 线尾随后追上来。
  function redPen(){
    var SHAFT=16, REACH=26, PEN=380, LAG=90, TAIL=400;
    var svg=document.querySelector('.here'), line=svg.querySelector('.ln'), head=svg.querySelector('.hd');
    var links=[].slice.call($('index').children), secs=links.map(function(a){return $(a.hash.slice(1))});
    var still=matchMedia('(prefers-reduced-motion:reduce)').matches, now=-1, raf=0, run=null, lock=0, bag=new AbortController();
    function tip(i){var a=links[i], p=a.parentNode; return {x:a.offsetLeft+a.offsetWidth+9,y:a.offsetTop+a.offsetHeight/2+1}}
    function land(p){return 'Q'+(p.x+SHAFT/2)+' '+(p.y-1.3)+' '+p.x+' '+p.y}
    function ease(t){t=Math.max(0,Math.min(1,t)); return 1-Math.pow(1-t,3)}
    function barb(p){head.setAttribute('d','M'+(p.x+5.4)+' '+(p.y-3.6)+'Q'+(p.x+2)+' '+(p.y-1.6)+' '+p.x+' '+p.y+'Q'+(p.x+2.6)+' '+(p.y+1.4)+' '+(p.x+5.8)+' '+(p.y+3.9))}
    function ink(s,e,len){line.setAttribute('stroke-dasharray',Math.max(.01,e-s)+' '+(len+9)); line.setAttribute('stroke-dashoffset',-s)}
    function rest(p){
      cancelAnimationFrame(raf); run=null; svg.classList.remove('moving');
      line.setAttribute('d','M'+(p.x+SHAFT)+' '+(p.y+.6)+land(p));
      line.removeAttribute('stroke-dasharray'); line.removeAttribute('stroke-dashoffset');
      barb(p); head.style.strokeDashoffset=0;
    }
    function draw(from,to){
      var p=tip(to), d='M'+(p.x+SHAFT)+' '+(p.y+.6)+land(p), e0=0;
      if(from>=0){
        var out=0, q, k; for(k=Math.min(from,to);k<=Math.max(from,to);k++) out=Math.max(out,tip(k).x);
        out+=SHAFT+REACH;
        if(run){q=line.getPointAtLength(run.e); q={x:q.x,y:q.y}; d='M'+q.x+' '+q.y}        // 还没画完又换了: 从笔尖接着走
        else{var o=tip(from); q={x:o.x+SHAFT,y:o.y+.6}; d='M'+o.x+' '+o.y+'Q'+(o.x+SHAFT/2)+' '+(o.y-1.3)+' '+q.x+' '+q.y; e0=SHAFT}
        var dy=p.y-q.y;
        d+='C'+out+' '+(q.y+dy*.04)+' '+out+' '+(p.y-dy*.04)+' '+(p.x+SHAFT)+' '+(p.y+.6)+land(p);
      }
      cancelAnimationFrame(raf); line.setAttribute('d',d);
      var len=line.getTotalLength(), t0=null, landed=null, off=head.style.strokeDashoffset===''?1:+head.style.strokeDashoffset;
      run={e:e0}; svg.classList.add('moving'); ink(0,e0,len);
      raf=requestAnimationFrame(function step(t){
        if(t0===null) t0=t;
        var k=t-t0, e=e0+(len-e0)*ease(k/PEN), s=from>=0?(len-SHAFT)*ease((k-LAG)/TAIL):0;
        run.e=e; ink(Math.min(s,e),e,len);
        if(landed===null&&len-e>2) head.style.strokeDashoffset=Math.min(1,off+k/60);
        else{if(landed===null){landed=k; barb(p)} head.style.strokeDashoffset=Math.max(0,1-(k-landed)/110)}
        if(k>=Math.max(PEN+110,LAG+TAIL)) return rest(p);
        raf=requestAnimationFrame(step);
      });
    }
    function go(i,jump){
      if(i===now&&!jump) return;
      var from=now; now=i;
      links.forEach(function(a,k){if(k===i) a.setAttribute('aria-current','true'); else a.removeAttribute('aria-current')});
      if(innerWidth<=820) return;
      if(still||jump) rest(tip(i)); else draw(from,i);
    }
    function place(jump){
      var y=innerHeight*.5, i=0;
      secs.forEach(function(s,k){if(s.getBoundingClientRect().top<=y) i=k});
      go(i,jump===true);
    }
    function settle(ms){clearTimeout(lock); lock=setTimeout(function(){lock=0; place()},ms)}
    var o={signal:bag.signal};
    links.forEach(function(a,i){a.addEventListener('click',function(){go(i); settle(500)},o)});
    addEventListener('scroll',function(){if(lock) settle(160); else place()},{passive:true,signal:bag.signal});
    addEventListener('resize',function(){place(true)},o);
    line.removeAttribute('d'); head.removeAttribute('d'); head.style.strokeDashoffset='';
    place();
    return {stop:function(){bag.abort(); cancelAnimationFrame(raf); clearTimeout(lock)}};
  }

  function foot(data){
    var f=$('foot'), t=data.checked&&new Date(data.checked), a=el('a','','学校官网的校园公告');
    a.href='https://www.xw.sjedu.cn/index.php?ac=Article&at=List&tid=178'; a.target='_blank'; a.rel='noopener';
    f.textContent='这不是学校官方网页。文字由程序从海报上识别，可能有错字，以海报原图为准。菜单来自'; f.append(a,'。');
    if(t) f.append(el('br'),'上次检查 '+(t.getMonth()+1)+'月'+t.getDate()+'日 '+('0'+t.getHours()).slice(-2)+':'+('0'+t.getMinutes()).slice(-2));
  }

  function load(first){
    return fetch('menu.json',{cache:'no-cache'}).then(function(r){if(!r.ok) throw 0; return r.json()}).then(function(data){
      foot(data);
      var s=JSON.stringify(data.articles.map(function(a){return [a.did,a.engine,a.images]}));
      if(s===stamp) return; stamp=s;
      var keep=weeks[at]&&weeks[at].start, today=iso(new Date());
      weeks=group(data);
      if(!weeks.length) throw 0;
      var k=weeks.findIndex(function(w){return w.start===(first?monday(today):keep)});
      at=k<0?weeks.length-1:k;
      if(first) show(today); else {var y=scrollY; show(); scrollTo({top:y,behavior:'instant'})}
    }).catch(function(e){
      if(!weeks.length) $('main').firstElementChild.textContent='还没有菜单数据。第一次启动要先下载并识别海报，几分钟后会自动出现。';
      if(e) console.error(e);
    });
  }
  $('older').onclick=function(){at--; show()};
  $('newer').onclick=function(){at++; show()};
  document.querySelector('.logo').onclick=function(e){
    e.preventDefault(); if(!weeks.length) return;
    var today=iso(new Date()), k=weeks.findIndex(function(w){return w.start===monday(today)});
    at=k<0?weeks.length-1:k; show(today);
  };
  load(true);
  setInterval(load,5*60*1000);
  document.addEventListener('visibilitychange',function(){if(!document.hidden) load()});
})();
