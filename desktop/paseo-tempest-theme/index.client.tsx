import type { PluginClientContext } from "@getpaseo/plugin/client";

export default function contribute(client: PluginClientContext) {
  const removeDark = client.addTheme({
    id: "tempest-dark",
    name: "Tempest Dark",
    appearance: "dark",
    colors: {
      background: "#080B10",
      foreground: "#E6EDF3",
      raised: "#0C1017",
      control: "#121822",
      border: "#18202B",
      accent: "#38BDF8",
      mutedForeground: "#9FB0C3",
      ring: "#38BDF8",
      sidebar: "#0C1017",
      sidebarHover: "#121822",
      sidebarSelected: "#182230",
      surface3: "#18202B",
      surface4: "#222E3F",
      foregroundExtraMuted: "#64748B",
    },
  });

  const removeLight = client.addTheme({
    id: "tempest-light",
    name: "Tempest Light",
    appearance: "light",
    colors: {
      background: "#F4F7FA",
      foreground: "#0F172A",
      raised: "#FFFFFF",
      control: "#EAF0F6",
      border: "#CBD5E1",
      accent: "#0284C7",
      mutedForeground: "#334155",
      ring: "#0284C7",
      sidebar: "#FFFFFF",
      sidebarHover: "#EAF0F6",
      sidebarSelected: "#DCE6F1",
      surface3: "#DCE4EE",
      surface4: "#CBD5E1",
      foregroundExtraMuted: "#64748B",
    },
  });

  return () => {
    removeDark();
    removeLight();
  };
}
