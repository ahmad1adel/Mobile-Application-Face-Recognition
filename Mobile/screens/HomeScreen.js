import React, { useState } from "react";
import { View, Text, Button, Image, ActivityIndicator, ScrollView, StyleSheet, Alert } from "react-native";
import * as ImagePicker from "expo-image-picker";
import { api } from "../api/client";
import UploadButton from "../components/UploadButton";

// safe constant for image media type: works with both older (MediaTypeOptions) and newer (MediaType) SDKs
const MEDIA_IMAGES =
  // prefer the newer name
  (ImagePicker && ImagePicker.MediaType && ImagePicker.MediaType.Images) ||
  // fall back to the older constant if present
  (ImagePicker && ImagePicker.MediaTypeOptions && ImagePicker.MediaTypeOptions.Images) ||
  // final fallback: the literal string 'Images' (expo will accept this as well)
  "Images";

export default function HomeScreen({ onNavigate }) {
  const [imageUri, setImageUri] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const pickImage = async () => {
    try {
      console.log("pickImage: requesting media library permission...");
      const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
      console.log("pickImage: permission result:", perm);
      if (!perm.granted) {
        Alert.alert("Permission required", "We need permission to access your photos.");
        return;
      }

      console.log("pickImage: launching image library with mediaTypes=", MEDIA_IMAGES);
      const res = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: MEDIA_IMAGES,
        quality: 0.8,
        base64: false,
      });

      console.log("pickImage: picker response:", res);
      if (res.canceled) return;
      // expo-sdk 48+: response structure: res.assets array
      const uri = res.assets && res.assets.length ? res.assets[0].uri : res.uri;
      console.log("pickImage: selected uri=", uri);
      setImageUri(uri);
      setResult(null);
    } catch (err) {
      console.error("pickImage: error", err);
      Alert.alert("Error", err.message || String(err));
    }
  };

  const takePhoto = async () => {
    try {
      console.log("takePhoto: requesting camera permission...");
      const perm = await ImagePicker.requestCameraPermissionsAsync();
      console.log("takePhoto: permission result:", perm);
      if (!perm.granted) {
        Alert.alert("Permission required", "We need camera permission.");
        return;
      }

      console.log("takePhoto: launching camera with mediaTypes=", MEDIA_IMAGES);
      const res = await ImagePicker.launchCameraAsync({ mediaTypes: MEDIA_IMAGES, quality: 0.8 });
      console.log("takePhoto: picker response:", res);
      if (res.canceled) return;
      const uri = res.assets && res.assets.length ? res.assets[0].uri : res.uri;
      console.log("takePhoto: captured uri=", uri);
      setImageUri(uri);
      setResult(null);
    } catch (err) {
      console.error("takePhoto: error", err);
      Alert.alert("Error", err.message || String(err));
    }
  };

  const sendToServer = async () => {
    if (!imageUri) {
      Alert.alert("No image", "Please pick an image first.");
      return;
    }
    setLoading(true);
    setResult(null);

    try {
      console.log("sendToServer: preparing upload for", imageUri);
      const uriParts = imageUri.split("/");
      const filename = uriParts[uriParts.length - 1];
      const match = /\.(\w+)$/.exec(filename);
      const type = match ? `image/${match[1]}` : `image`;

      const formData = new FormData();
      formData.append("image", {
        uri: imageUri,
        name: filename,
        type,
      });

      console.log("sendToServer: posting form data to /recognize");
      // axios with FormData in Expo: important to let axios set headers
      const res = await api.post("/recognize", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      console.log("sendToServer: response:", res && res.data ? res.data : res);
      if (res.data && res.data.success) {
        // Capture device timestamp when match occurs
        const now = new Date();
        const timestamp = now.toLocaleTimeString();
        setResult({ ...res.data, processedAt: timestamp });
      } else {
        Alert.alert("Analysis failed", (res.data && res.data.error) || "Unknown error");
      }
    } catch (err) {
      console.error("sendToServer: error", err);
      Alert.alert("Request error", err?.response?.data?.error || err.message || String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Face Recognizer (Mobile)</Text>

      <View style={{ height: 12 }} />

      <UploadButton title="Pick from Gallery" onPress={pickImage} />
      <View style={{ height: 8 }} />
      <UploadButton title="Take Photo" onPress={takePhoto} />

      <View style={{ height: 8 }} />
      <Button title="Add Person" onPress={() => onNavigate?.("AddPerson")} />

      {imageUri && (
        <>
          <Image source={{ uri: imageUri }} style={styles.preview} />
          <View style={{ height: 8 }} />
          <Button title="Analyze" onPress={sendToServer} />
        </>
      )}

      {loading && <ActivityIndicator size="large" style={{ marginTop: 16 }} />}

      {result && (
        <View style={styles.resultBox}>
          <Text style={styles.resultTitle}>Result</Text>
          {result.name ? (
            <>
              <Text style={styles.resultName}>Name: {result.name}</Text>
              <Text>Score: {result.score?.toFixed(4) ?? "—"}</Text>
            </>
          ) : (
            <Text style={styles.noMatch}>Not Authorized</Text>
          )}
          <Text style={styles.maskInfo}>Masked: {result.masked ? "Yes" : "No"}</Text>

          <View style={styles.metricsContainer}>
            <Text style={styles.metricText}>Speed: {result.inference_time?.toFixed(3)}s</Text>
          </View>
        </View>
      )}

      <View style={{ height: 80 }} />
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    padding: 18,
    alignItems: "stretch",
  },
  title: {
    fontSize: 20,
    fontWeight: "700",
    textAlign: "center",
  },
  preview: {
    width: "100%",
    height: 300,
    marginTop: 12,
    borderRadius: 8,
    resizeMode: "cover",
  },
  resultBox: {
    marginTop: 16,
    padding: 12,
    borderRadius: 8,
    backgroundColor: "#f2f2f2",
  },
  resultTitle: {
    fontWeight: "700",
    marginBottom: 6,
  },
  resultName: {
    fontSize: 18,
    fontWeight: "600",
    color: "#2c3e50",
  },
  noMatch: {
    fontSize: 18,
    fontWeight: "600",
    color: "#e74c3c",
    marginVertical: 4,
  },
  maskInfo: {
    marginTop: 8,
    fontStyle: "italic",
    color: "#7f8c8d",
  },
  metricsContainer: {
    marginTop: 12,
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: "#ddd",
    flexDirection: "row",
    justifyContent: "space-between",
  },
  metricText: {
    fontSize: 12,
    color: "#95a5a6",
  },
});
