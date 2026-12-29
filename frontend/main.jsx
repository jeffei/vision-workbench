import {useCallback, useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import {ToastContext} from './shared/hooks';
import {request} from './shared/media.mjs';
import Detect from './detect/Detect';
import Relate from './relate/Relate';
import Segment from './segment/Segment';

const segmentPage = location.pathname === '/segment.html';

function Header({workspace, select, connection}) {
  function fullscreen() {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {});
    }
  }
  return (
    <header>
      <a className="brand" href="/">
        <span className="brand-icon">◎</span>
        <div>
          <strong>
            视界 <span>VISION LAB</span>
          </strong>
          <small>开放词汇 · 智能视觉演示中心</small>
        </div>
      </a>
      <nav aria-label="能力工作台">
        {Object.entries({
          see: 'Detect Anything',
          relate: 'Relate Anything',
        }).map(([id, title]) =>
          segmentPage ? (
            <a key={id} href={id === 'see' ? '/' : '/#relate'}>
              {title}
            </a>
          ) : (
            <button
              key={id}
              className={id === workspace ? 'active' : ''}
              data-workspace={id}
              aria-pressed={id === workspace}
              onClick={() => select(id)}
            >
              {title}
            </button>
          ),
        )}
        <a
          href="/segment.html"
          className={segmentPage ? 'active' : ''}
          aria-current={segmentPage ? 'page' : undefined}
        >
          Segment Anything
        </a>
      </nav>
      <div className="top-right">
        <span id="connection" className="status">
          {!segmentPage && (
            <i
              style={
                connection === '未连接' ? {background: '#fa86a2'} : undefined
              }
            />
          )}
          {connection}
        </span>
        {!segmentPage && (
          <button
            id="fullscreen"
            className="icon-button"
            title="全屏展示"
            onClick={fullscreen}
          >
            ⛶
          </button>
        )}
      </div>
    </header>
  );
}

function App() {
  const [workspace, setWorkspace] = useState(
    location.hash === '#relate' ? 'relate' : 'see',
  );
  const [connection, setConnection] = useState('连接中');
  const [models, setModels] = useState([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const timer = useRef(null);
  const toast = useCallback((text) => {
    setMessage(text);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setMessage(''), 3500);
  }, []);
  async function refresh() {
    try {
      const state = await request('/api/health');
      setModels(state.models);
      setConnection('已连接');
    } catch {
      setConnection('未连接');
    }
  }
  useEffect(() => {
    if (!segmentPage) {
      refresh();
    }
    return () => clearTimeout(timer.current);
  }, []);
  function select(id) {
    if (busy) {
      return toast('当前分析完成后再切换工作台');
    }
    setWorkspace(id);
  }
  return (
    <ToastContext.Provider value={toast}>
      <Header workspace={workspace} select={select} connection={connection} />
      {segmentPage ? (
        <Segment setConnection={setConnection} />
      ) : (
        <>
          <Detect
            active={workspace === 'see'}
            models={models}
            refresh={refresh}
            busy={busy && workspace === 'see'}
            setBusy={setBusy}
          />
          <Relate
            active={workspace === 'relate'}
            models={models}
            refresh={refresh}
            busy={busy && workspace === 'relate'}
            setBusy={setBusy}
          />
        </>
      )}
      <div
        id="toast"
        role="status"
        className={message ? 'toast' : 'toast hidden'}
      >
        {message}
      </div>
    </ToastContext.Provider>
  );
}

createRoot(document.getElementById('root')).render(<App />);
