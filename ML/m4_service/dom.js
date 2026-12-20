async () => {
  const match = location.pathname.match(/^\/(?:[^/]+\/)?vakansii\/[^/]+_(\d+)\/?$/)
  if (location.protocol !== 'https:' || !['avito.ru','www.avito.ru','m.avito.ru'].includes(location.hostname) || !match)
    return alert('Откройте отдельную вакансию Авито.')
  if (/доступ ограничен|подтвердите.{0,30}(человек|робот)|проверка безопасности|капча|объявление (закрыто|снято|удалено)/i.test(document.body.innerText) || document.querySelector('iframe[src*="captcha"]'))
    return alert('Карточка недоступна.')
  const visible = el => el && el.getClientRects().length && getComputedStyle(el).visibility === 'visible'
  const root = document.createElement('main')
  const add = (name, value) => {
    const field = document.createElement('div')
    field.dataset.marker = 'item-view/' + name
    for (const line of value.split('\n')) field.append(line, document.createElement('br'))
    root.append(field)
  }
  for (const name of ['title-info','item-id','item-description','item-params','item-price-container','item-price','item-address','address','location']) {
    for (const el of document.querySelectorAll('[data-marker="item-view/'+name+'"]')) {
      if (!visible(el)) continue
      if (name === 'item-params' && [...el.querySelectorAll('button,[role="button"]')].some(b=>visible(b) && /^(ещ[её]|показать|раскрыть)/i.test(b.innerText.trim())))
        return alert('Сначала раскройте все параметры вакансии.')
      add(name,el.innerText)
    }
  }
  const heading = [...document.querySelectorAll('h2,h3')].find(el=>visible(el) && el.innerText.trim()==='Расположение')
  if (visible(heading?.nextElementSibling)) add('location',heading.nextElementSibling.innerText.split('\n')[0])
  if (!root.querySelector('[data-marker="item-view/item-description"]') || !root.querySelector('[data-marker="item-view/item-params"]'))
    return alert('Параметры или описание не найдены. Проверьте карточку.')
  for (const tag of document.querySelectorAll('link[rel="canonical"],meta[property="og:url"]')) {
    const id = (tag.href || tag.content || '').split('?')[0].match(/_(\d+)\/?$/)
    if (id && id[1] !== match[1]) return alert('ID страницы изменился. Откройте карточку заново.')
  }
  const link = document.createElement('link')
  link.rel = 'canonical'
  link.href = location.origin + location.pathname
  root.prepend(link)
  const snapshot = root.outerHTML
  try {
    await navigator.clipboard.writeText(snapshot)
    alert('Поля скопированы. Вставьте их в Навигатор зарплат с помощью Ctrl+V.')
  } catch {
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob(['<meta charset="utf-8">',snapshot],{type:'text/html'}))
    a.download = 'vacancy-'+match[1]+'.html'
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),1000)
  }
}
