import type { MetadataRoute } from "next";
import { results } from "@/lib/results";
import { page } from "@/lib/text";

export const dynamic = "force-static";

export default function sitemap(): MetadataRoute.Sitemap {
  const { published } = results.site;
  return [{ url: page, ...(published && { lastModified: published }) }];
}
