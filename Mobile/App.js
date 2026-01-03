import React, { useState } from "react";
import HomeScreen from "./screens/HomeScreen";
import AddPersonScreen from "./screens/AddPersonScreen";

export default function App() {
  const [route, setRoute] = useState("Home");
  return route === "Home" ? <HomeScreen onNavigate={setRoute} /> : <AddPersonScreen onNavigate={setRoute} />;
}
