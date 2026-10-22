
(()=>{
  const config=window.I2LP_CONFIG||{};
  for(const kind of ['paper','code']){
    const button=document.querySelector('[data-resource="'+kind+'"]');
    const url=config[kind+'Url'];
    if(url && /^https:\/\//i.test(url)){
      const link=document.createElement('a');
      link.className=button.className+' primary';
      link.href=url;link.target='_blank';link.rel='noopener noreferrer';
      link.innerHTML=button.innerHTML.replace(' · forthcoming','');
      button.replaceWith(link);
    }
  }
  if(config.paperUrl&&config.codeUrl){
    document.querySelector('.availability').hidden=true;
    document.querySelector('#release-message').textContent='The paper and implementation are available through the links above. The repository includes instructions and experiment configurations.';
    document.querySelector('.release-state').textContent='AVAILABLE';
  }
  if(config.groupUrl&&/^https:\/\//i.test(config.groupUrl)){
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
  document.querySelector('#download-citation').addEventListener('click',event=>{
    event.preventDefault();const blob=new Blob([document.querySelector('#bibtex-code').textContent+'\n'],{type:'text/plain;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='i2lp.bib';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  const dialog=document.querySelector('.lightbox');
  document.querySelectorAll('[data-zoom]').forEach(button=>button.addEventListener('click',()=>{
    const source=button.querySelector('img');const image=dialog.querySelector('img');image.src=source.src;image.alt=source.alt;
    if(typeof dialog.showModal==='function')dialog.showModal();else window.open(source.src,'_blank','noopener');
  }));
  dialog.querySelector('button').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dialog.close();}});
})();
