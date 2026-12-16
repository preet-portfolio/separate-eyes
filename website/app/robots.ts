import type { MetadataRoute } from "next";
import { results } from "@/lib/results";

export const dynamic = "force-static";

export default function robots(): MetadataRoute.Robots {
  return { rules: { userAgent: "*", allow: "/" }, sitemap: `${results.site.url}/sitemap.xml` };
}
