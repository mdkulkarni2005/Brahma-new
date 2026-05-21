import { Hono } from "hono";
import type { AuthenticatedEnv } from "../middleware/require-auth";
import { listNvidiaModels } from "../lib/nvidia";

const app = new Hono<AuthenticatedEnv>()
  .get("/nvidia", async (c) => {
    try {
      const models = await listNvidiaModels();
      return c.json({ models });
    } catch (error) {
      console.error("Failed to list NVIDIA NIM models", error);
      return c.json({ error: "Failed to load NVIDIA NIM models" }, 502);
    }
  });

export default app;
