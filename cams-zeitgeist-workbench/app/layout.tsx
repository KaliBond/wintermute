import type { Metadata } from "next";
import "./globals.css";
export const metadata: Metadata = {title:"CAMS Zeitgeist Workbench",description:"Trajectories, Paladin voices and research lineage.",icons:{icon:"/favicon.svg"}};
export default function RootLayout({children}:{children:React.ReactNode}){return <html lang="en-AU"><body>{children}</body></html>}
