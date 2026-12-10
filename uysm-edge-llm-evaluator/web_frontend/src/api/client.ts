import axios, { AxiosError } from 'axios'

/** Statik demo (VITE_DEMO=1): arka uç yok, GET'ler public/demo/*.json anlık görüntülerinden gelir. */
export const IS_DEMO = import.meta.env.VITE_DEMO === '1'

/** Use Vite proxy to FastAPI (same origin) by default. */
export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE ?? '',
})

/** '/api/collection-options' + {embed_model: 'a:b'} -> 'collection-options_embed_model_a_b' */
export function demoKey(url: string, params?: Record<string, unknown>): string {
  const query = new URLSearchParams(
    Object.entries(params ?? {}).map(([k, v]) => [k, String(v)]),
  ).toString()
  return (url.replace(/^\/api\//, '') + (query ? `?${query}` : '')).replace(/[/?=:&]/g, '_')
}

if (IS_DEMO) {
  api.defaults.adapter = async (config) => {
    if ((config.method ?? 'get').toLowerCase() === 'get') {
      const resp = await fetch(`/demo/${demoKey(config.url ?? '', config.params)}.json`)
      // Pages bilinmeyen yolda index.html döner; yalnızca JSON kabul edilir.
      if (resp.ok && resp.headers.get('content-type')?.includes('json')) {
        return { data: await resp.json(), status: 200, statusText: 'OK', headers: {}, config }
      }
    }
    throw new AxiosError('Statik demo: bu işlem arka uç gerektirir.', 'ERR_DEMO', config)
  }
}
