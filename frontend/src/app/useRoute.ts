import { useEffect, useState } from "react";

import { parseRoute, type Route } from "./routes";

/** The current route, following ``hashchange``. ``null`` means "not found". */
export function useRoute(): Route | null {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash));
  useEffect(() => {
    const update = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}
