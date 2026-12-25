// Replacing a watch invalidates late snapshots, events and retry timers together.
export function watch(session) {
  session.watch?.close?.();
  const current = {};
  session.watch = current;
  return current;
}

export function retry(session, reconnect, delay) {
  const current = watch(session);
  const timer = setTimeout(() => reconnect(session, Math.min(delay * 2, 15000)), delay);
  current.close = () => clearTimeout(timer);
}

export function subscribe(session, cursor, receive, reconnect) {
  const current = watch(session);
  const source = new EventSource(`/sessions/${session.session_id}/events?after=${cursor}`);
  current.close = () => source.close();
  const types = ["run_started", "step", "run_finished", "session_state", "session_error", "reset"];
  for (const type of types) {
    source.addEventListener(type, event => {
      if (session.watch === current) receive(type, JSON.parse(event.data));
    });
  }
  source.onerror = () => {
    if (session.watch === current) reconnect();
  };
}
