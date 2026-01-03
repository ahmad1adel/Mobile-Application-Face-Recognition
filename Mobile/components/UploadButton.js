import React from "react";
import { TouchableOpacity, Text, StyleSheet } from "react-native";

export default function UploadButton({ title = "Pick Image", onPress }) {
  return (
    <TouchableOpacity style={styles.btn} onPress={onPress}>
      <Text style={styles.txt}>{title}</Text>
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  btn: {
    backgroundColor: "#1e90ff",
    paddingVertical: 12,
    paddingHorizontal: 16,
    borderRadius: 8,
    alignItems: "center",
  },
  txt: {
    color: "white",
    fontWeight: "600",
  },
});
