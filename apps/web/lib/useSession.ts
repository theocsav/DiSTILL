import { useCallback, useEffect, useState } from "react";
import { fetchMe } from "./api";

export type SessionState = {
  /** Undefined while the first /auth/me check is in flight. */
  user: string | null | undefined;
  isAdmin: boolean;
  refresh: () => Promise<void>;
  clear: () => void;
};

export function useSession(): SessionState {
  const [user, setUser] = useState<string | null | undefined>(undefined);
  const [isAdmin, setIsAdmin] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const data = await fetchMe();
      setUser(data.username);
      setIsAdmin(Boolean(data.is_admin));
    } catch {
      setUser(null);
      setIsAdmin(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const clear = useCallback(() => {
    setUser(null);
    setIsAdmin(false);
  }, []);

  return { user, isAdmin, refresh, clear };
}
