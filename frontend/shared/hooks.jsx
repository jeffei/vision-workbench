import { createContext, useContext, useEffect, useEffectEvent, useState } from 'react';
import { request } from './media.mjs';

export const ToastContext = createContext(null);

// Only the latest selection can replace the displayed media.
export function useMedia(initial, read, onLoaded) {
  const toast = useContext(ToastContext);
  const [media, setMedia] = useState(null);
  const [pending, load] = useState(initial);
  const [version, setVersion] = useState(0);
  const accept = useEffectEvent((next) => onLoaded?.(next));
  useEffect(() => {
    if (!pending) return;
    let stale = false;
    read(pending)
      .then((next) => {
        if (stale) {
          next.dispose?.();
          return;
        }
        setMedia(next);
        setVersion((v) => v + 1);
        accept(next);
      })
      .catch((error) => {
        if (!stale) toast(error.message);
      })
      .finally(() => {
        if (!stale) load(null);
      });
    return () => {
      stale = true;
    };
  }, [pending, read, toast]);
  useEffect(() => media?.dispose, [media]);
  return { media, load, pending, version };
}

export function usePoll(url, interval, update) {
  const onResponse = useEffectEvent(update);
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    const timer = setInterval(async () => {
      try {
        const state = await request(url, undefined, controller.signal);
        if (!controller.signal.aborted) onResponse(state);
      } catch {
        /* Keep the current progress while the server is busy. */
      }
    }, interval);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [url, interval]);
}
