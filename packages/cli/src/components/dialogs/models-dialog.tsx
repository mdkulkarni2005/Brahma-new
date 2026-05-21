import { useCallback, useEffect, useState } from "react";
import { TextAttributes } from "@opentui/core";
import { useDialog } from "../../providers/dialog";
import { DialogSearchList } from "../dialog-search-list";
import { apiClient } from "../../lib/api-client";

type ModelItem = {
  id: string;
  // "builtin" = static Anthropic/OpenAI registry; "nvidia" = live NIM model.
  source: "builtin" | "nvidia";
  // NIM models that reliably support tool calling (so the agent works fully).
  toolCapable: boolean;
};

type NvidiaStatus = "loading" | "ready" | "error";

type ModelsDialogContentProps = {
  models: string[];
  onSelectModel: (modelId: string) => void;
};

export const ModelsDialogContent = ({
  models,
  onSelectModel,
}: ModelsDialogContentProps) => {
  const dialog = useDialog();
  const [nvidiaModels, setNvidiaModels] = useState<ModelItem[]>([]);
  const [nvidiaStatus, setNvidiaStatus] = useState<NvidiaStatus>("loading");

  useEffect(() => {
    let ignore = false;

    const loadNvidiaModels = async () => {
      try {
        const res = await apiClient.models.nvidia.$get();
        if (!res.ok) throw new Error("NVIDIA NIM request failed");

        const body = await res.json();
        if (ignore) return;

        setNvidiaModels(
          body.models.map((model) => ({
            id: model.id,
            source: "nvidia" as const,
            toolCapable: model.toolCapable,
          })),
        );
        setNvidiaStatus("ready");
      } catch {
        if (!ignore) setNvidiaStatus("error");
      }
    };

    void loadNvidiaModels();
    return () => {
      ignore = true;
    };
  }, []);

  // Built-in models first, then NIM models (already sorted tool-capable-first
  // by the server).
  const items: ModelItem[] = [
    ...models.map((id) => ({ id, source: "builtin" as const, toolCapable: true })),
    ...nvidiaModels,
  ];

  const handleSelect = useCallback(
    (item: ModelItem) => {
      onSelectModel(item.id);
      dialog.close();
    },
    [dialog, onSelectModel],
  );

  return (
    <box flexDirection="column" gap={1}>
      <DialogSearchList
        items={items}
        onSelect={handleSelect}
        filterFn={(item, query) => item.id.toLowerCase().includes(query.toLowerCase())}
        renderItem={(item, isSelected) => (
          <box flexDirection="row" gap={1}>
            <text selectable={false} fg={isSelected ? "black" : "white"}>
              {item.id}
            </text>
            {item.source === "nvidia" && (
              <text selectable={false} fg={isSelected ? "black" : "gray"}>
                {item.toolCapable ? "[NVIDIA · tools]" : "[NVIDIA]"}
              </text>
            )}
          </box>
        )}
        getKey={(item) => `${item.source}:${item.id}`}
        placeholder="Search models"
        emptyText="No matching models"
      />
      {nvidiaStatus === "loading" && (
        <text attributes={TextAttributes.DIM}>Loading NVIDIA NIM models…</text>
      )}
      {nvidiaStatus === "error" && (
        <text attributes={TextAttributes.DIM}>
          NVIDIA NIM models unavailable — check NVIDIA_NIM_API_KEY on the server
        </text>
      )}
    </box>
  );
};
