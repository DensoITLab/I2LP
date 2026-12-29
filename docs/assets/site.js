(()=>{
  const config=window.I2LP_CONFIG||{};
  for(const link of document.querySelectorAll('a[data-resource]')){
    const url=config[link.dataset.resource+'Url'];
    if(url && /^https:\/\//i.test(url)) link.href=url;
  }
  if(config.groupUrl&&/^https:\/\//i.test(config.groupUrl)&&document.querySelector('.brand')){
    const brand=document.querySelector('.brand');
    const link=document.createElement('a');link.href=config.groupUrl;link.className=brand.className;link.innerHTML=brand.innerHTML;brand.replaceWith(link);
  }
  const tabs=Array.from(document.querySelectorAll('[role="tab"]'));
  function selectTab(tab,focus=false){
    tabs.forEach(t=>{const selected=t===tab;t.setAttribute('aria-selected',String(selected));t.tabIndex=selected?0:-1;document.getElementById(t.getAttribute('aria-controls')).hidden=!selected;});
    if(focus)tab.focus();
  }
  tabs.forEach((tab,index)=>{
    tab.addEventListener('click',()=>selectTab(tab));
    tab.addEventListener('keydown',event=>{
      let next;
      if(event.key==='ArrowRight')next=(index+1)%tabs.length;
      if(event.key==='ArrowLeft')next=(index-1+tabs.length)%tabs.length;
      if(event.key==='Home')next=0;
      if(event.key==='End')next=tabs.length-1;
      if(next!==undefined){event.preventDefault();selectTab(tabs[next],true);tabs[next].scrollIntoView({block:'nearest',inline:'nearest'});}
    });
  });
  let toastTimer;
  function notify(text){const toast=document.querySelector('.toast');toast.textContent=text;toast.hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>toast.hidden=true,2500);}
  document.querySelector('#copy-citation').addEventListener('click',async()=>{
    const text=document.querySelector('#bibtex-code').textContent;
    try{
      if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText(text);
      else{const area=document.createElement('textarea');area.value=text;area.style.position='fixed';area.style.opacity='0';document.body.appendChild(area);area.select();const ok=document.execCommand('copy');area.remove();if(!ok)throw new Error('copy unavailable');}
      notify('BibTeX copied');
    }catch(error){const range=document.createRange();range.selectNodeContents(document.querySelector('#bibtex-code'));window.getSelection().removeAllRanges();window.getSelection().addRange(range);notify('Citation selected. Press Ctrl+C or ⌘C to copy.');}
  });
  const dialog=document.querySelector('.lightbox');
  document.querySelectorAll('[data-zoom]').forEach(button=>button.addEventListener('click',()=>{
    const source=button.querySelector('img');const image=dialog.querySelector('img');image.src=source.src;image.alt=source.alt;
    if(typeof dialog.showModal==='function')dialog.showModal();else window.open(source.src,'_blank','noopener');
  }));
  dialog.querySelector('button').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}});
  const apData = {
    5: {baseline: 1.5, ours: 33.7, baseBops: '3.9040', ourBops: '3.9039'},
    6: {baseline: 17.0, ours: 38.6, baseBops: '5.6217', ourBops: '5.6215'},
    8: {baseline: 39.4, ours: 41.4, baseBops: '9.9943', ourBops: '9.9942'}
  };
  const budgets = document.querySelectorAll('[data-budget]');
  const [baseBops, ourBops] = document.querySelectorAll('#chart-context strong');
  budgets.forEach(button => button.addEventListener('click', () => {
    const budget = button.dataset.budget;
    const data = apData[budget];
    budgets.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    document.querySelector('#baseline-ap').textContent = data.baseline.toFixed(1);
    document.querySelector('#i2lp-ap').textContent = data.ours.toFixed(1);
    document.querySelector('#baseline-bar').style.width = (data.baseline / 45 * 100) + '%';
    document.querySelector('#i2lp-bar').style.width = (data.ours / 45 * 100) + '%';
    document.querySelector('#chart-gain').textContent = '+' + (data.ours - data.baseline).toFixed(1) + ' AP';
    baseBops.textContent = data.baseBops;
    ourBops.textContent = data.ourBops;
    document.querySelector('#ap-chart').setAttribute('aria-label', 'DETR-R50 COCO AP comparison at a ' + budget + '-bit-equivalent BOPs budget');
  }));
})();
