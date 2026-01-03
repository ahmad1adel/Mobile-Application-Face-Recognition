import React, { useState } from "react";
import { View, Text, TextInput, Button, Image, Alert, ActivityIndicator, ScrollView, StyleSheet } from "react-native";
import * as ImagePicker from "expo-image-picker";
import { api } from "../api/client";

const MEDIA_IMAGES =
  (ImagePicker && ImagePicker.MediaType && ImagePicker.MediaType.Images) ||
  (ImagePicker && ImagePicker.MediaTypeOptions && ImagePicker.MediaTypeOptions.Images) ||
  "Images";

export default function AddPersonScreen({ onNavigate }) {
  const [name, setName] = useState("");
  const [images, setImages] = useState([]);
  const [loading, setLoading] = useState(false);

  const pickImages = async () => {
    try {
      const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
      if (!perm.granted) {
        Alert.alert("Permission required", "We need permission to access your photos.");
        return;
      }
      const res = await ImagePicker.launchImageLibraryAsync({
        mediaTypes: MEDIA_IMAGES,
        quality: 0.8,
        base64: false,
        allowsMultipleSelection: true,
      });
      console.log("pickImages: response", res);
      if (res.canceled) return;
      const picks = res.assets && res.assets.length ? res.assets : [res];
      const mapped = picks.map((a) => {
        const uri = a.uri || a;
        const parts = uri.split("/");
        const filename = parts[parts.length - 1];
        const match = /\.(\w+)$/.exec(filename);
        const type = match ? `image/${match[1]}` : "image/jpeg";
        return { uri, name: filename, type };
      });
      setImages((s) => [...s, ...mapped].slice(0, 50));
    } catch (err) {
      console.error("pickImages error", err);
      Alert.alert("Error", String(err));
    }
  };

  const takePhoto = async () => {
    try {
      const perm = await ImagePicker.requestCameraPermissionsAsync();
      if (!perm.granted) {
        Alert.alert("Permission required", "We need camera permission.");
        return;
      }
      const res = await ImagePicker.launchCameraAsync({ mediaTypes: MEDIA_IMAGES, quality: 0.8 });
      console.log("takePhoto: response", res);
      if (res.canceled) return;
      const a = res.assets && res.assets.length ? res.assets[0] : res;
      const uri = a.uri;
      const parts = uri.split("/");
      const filename = parts[parts.length - 1];
      const match = /\.(\w+)$/.exec(filename);
      const type = match ? `image/${match[1]}` : "image/jpeg";
      setImages((s) => [...s, { uri, name: filename, type }].slice(0, 50));
    } catch (err) {
      console.error("takePhoto error", err);
      Alert.alert("Error", String(err));
    }
  };

  const removeImageAt = (idx) => setImages((s) => s.filter((_, i) => i !== idx));

  const upload = async () => {
    if (!name.trim()) {
      Alert.alert("Missing name", "Please enter the person's name.");
      return;
    }
    if (images.length < 10) {
      Alert.alert("Need more images", "Please add at least 10 images.");
      return;
    }
    setLoading(true);
    try {
      console.log("AddPerson upload ->", { name, count: images.length });
      const formData = new FormData();
      formData.append("name", name);
      images.forEach((img, i) => {
        formData.append("images", {
          uri: img.uri,
          name: img.name || `photo_${i}.jpg`,
          type: img.type || "image/jpeg",
        });
      });

      const resp = await api.post("/add-person", formData, { headers: { "Content-Type": "multipart/form-data" } });
      console.log("AddPerson upload response", resp && resp.data ? resp.data : resp);
      Alert.alert("Success", "Person added.");
      setName("");
      setImages([]);
      onNavigate?.("Home");
    } catch (err) {
      console.error("AddPerson upload error", err);
      Alert.alert("Upload failed", err?.response?.data?.error || err.message || String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Add Person (≥10 images)</Text>

      <Text style={styles.label}>Name</Text>
      <TextInput value={name} onChangeText={setName} placeholder="Full name" style={styles.input} />

      <View style={{ height: 8 }} />
      <View style={styles.row}>
        <Button title="Pick Images" onPress={pickImages} />
        <View style={{ width: 12 }} />
        <Button title="Take Photo" onPress={takePhoto} />
        <View style={{ width: 12 }} />
        <Button title="Clear" onPress={() => setImages([])} />
      </View>

      <Text style={{ marginTop: 12 }}>Images ({images.length}) - minimum 10</Text>
      <View style={styles.previewContainer}>
        {images.map((it, idx) => (
          <View key={idx} style={styles.thumbWrap}>
            <Image source={{ uri: it.uri }} style={styles.thumb} />
            <Button title="X" onPress={() => removeImageAt(idx)} />
          </View>
        ))}
      </View>

      <View style={{ height: 12 }} />
      {loading ? (
        <ActivityIndicator size="large" />
      ) : (
        <Button title={`Add Person (${images.length >= 10 ? "Ready" : `Need ${10 - images.length}`})`} onPress={upload} disabled={images.length < 10} />
      )}

      <View style={{ height: 18 }} />
      <Button title="Back" onPress={() => onNavigate?.("Home")} />
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { padding: 16 },
  title: { fontSize: 18, fontWeight: "700", marginBottom: 12 },
  label: { fontWeight: "700", marginBottom: 6 },
  input: { borderWidth: 1, borderColor: "#ccc", padding: 8, marginBottom: 12, borderRadius: 6 },
  row: { flexDirection: "row", marginBottom: 12, alignItems: "center" },
  previewContainer: { flexDirection: "row", flexWrap: "wrap", marginTop: 8 },
  thumbWrap: { width: 90, margin: 6, alignItems: "center" },
  thumb: { width: 80, height: 80, borderRadius: 6 },
});
