import {
  createContext,
  useContext,
  useEffect,
  useEffectEvent,
  useState,
} from 'react';
import {request} from './media.mjs';

export const ToastContext = createContext(null);

/**
 * Publishes only the latest selection. A stale read still owns its resources
 * until it finishes, so dispose of its result without updating the workspace.
 */
export function useMedia(initial, read, onLoaded) {
  const toast = useContext(ToastContext);
  const [media, setMedia] = useState(null);
  const [pending, load] = useState(initial);
  const [version, setVersion] = useState(0);
  const accept = useEffectEvent((next) => onLoaded?.(next));
  useEffect(() => {
    if (!pending) {
      return;
    }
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
        if (!stale) {
          toast(error.message);
        }
      })
      .finally(() => {
        if (!stale) {
          load(null);
        }
      });
    return () => {
      stale = true;
    };
  }, [pending, read, toast]);
  useEffect(() => media?.dispose, [media]);
  return {media, load, pending, version};
}

/** Polls while a URL is set and aborts pending requests on cleanup. */
export function usePoll(url, interval, update) {
  const onResponse = useEffectEvent(update);
  useEffect(() => {
    if (!url) {
      return;
    }
    const controller = new AbortController();
    const timer = setInterval(async () => {
      try {
        const state = await request(url, undefined, controller.signal);
        if (!controller.signal.aborted) {
          onResponse(state);
        }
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
