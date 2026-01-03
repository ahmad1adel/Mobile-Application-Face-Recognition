import axios from "axios";
import Constants from "expo-constants";

// Determine a base host that the mobile app can reach:
// - If running inside Expo Go, Constants.manifest?.debuggerHost contains '<ip>:<port>' when available.
// - For Android emulator use 10.0.2.2 to reach host machine.
// - Otherwise fall back to localhost.
let host = "783b838289ea.ngrok-free.app";

// try {
//   const dbg = Constants.manifest?.debuggerHost || Constants.expoConfig?.hostUri || null;
//   if (dbg) {
//     // debuggerHost is like '192.168.1.10:19000'
//     const parts = dbg.split(":");
//     if (parts && parts.length) host = parts[0];
//   } else if (Constants.manifest2 && Constants.manifest2.extra && Constants.manifest2.extra.host) {
//     host = Constants.manifest2.extra.host;
//   }
// } catch (e) {
//   // ignore and keep default
// }

// On Android emulators the host machine is reachable at 10.0.2.2
// const isAndroidEmulator = typeof navigator !== "undefined" && navigator.product === "ReactNative" && /Android/.test(Constants.platform?.android?.osVersion || "");
// if (isAndroidEmulator && host === "127.0.0.1") host = "10.0.2.2";

export const BASE_URL = `https://${host}`;
export const api = axios.create({
  baseURL: BASE_URL,
  timeout: 60000,
});

console.log("api client base URL ->", BASE_URL);
