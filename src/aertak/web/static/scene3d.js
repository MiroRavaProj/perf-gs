// The 3D scene of a model, streamed with Spark. Models are in metres, z up, as in Studio.

import * as THREE from "./vendor/three.module.min.js";
import { MapControls } from "./vendor/MapControls.js";
import { SparkRenderer, SplatMesh } from "./vendor/spark.module.min.js";

export function sceneView(parts, info) {
  const { layer, tools, foot, hint, say } = parts;
  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio || 1));
  renderer.setClearColor(0x1a1b1e);
  layer.append(renderer.domElement);
  const look = info.look || { center: [0, 0, 0], size: 100 };
  const middle = new THREE.Vector3(...look.center);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, 1, Math.max(0.1, look.size / 2000), look.size * 30);
  camera.up.set(0, 0, 1);
  const controls = new MapControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.zoomToCursor = true;
  controls.maxPolarAngle = Math.PI * 0.98;
  controls.minDistance = look.size / 500;
  controls.maxDistance = look.size * 8;

  const spark = new SparkRenderer({ renderer, pagedExtSplats: true });
  scene.add(spark);
  const address = new URL(info.scene.url + "?v=" + info.scene.version, location.href).href;
  const splats = new SplatMesh({ url: address, paged: true });
  scene.add(splats);
  let closed = false;
  splats.initialized.then(() => { if (!closed) say(""); })
    .catch(error => { if (!closed) say("The 3D view could not be loaded: " + error.message, true); });

  let photos = null;
  function togglePhotos(b) {
    if (!photos && info.photos) {
      const shape = new THREE.BufferGeometry();
      shape.setAttribute("position", new THREE.Float32BufferAttribute(info.photos.flat(), 3));
      photos = new THREE.Points(shape, new THREE.PointsMaterial({ color: 0x4c8dff, size: 6, sizeAttenuation: false }));
      photos.visible = false;
      scene.add(photos);
    }
    if (photos) {
      photos.visible = !photos.visible;
      b.setAttribute("aria-pressed", String(photos.visible));
    }
  }

  function from(x, y, z) {
    controls.target.copy(middle);
    camera.position.set(x, y, z).multiplyScalar(look.size).add(middle);
    controls.update();
  }
  const start = () => from(0, -0.75, 0.66);
  start();

  const add = (text, title, act) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.title = title;
    b.addEventListener("click", () => act(b));
    tools.append(b);
  };
  add("Reset", "Back to the first view", start);
  add("From above", "Look straight down, north up", () => from(0, -0.001, 1.1));
  if (info.photos) add("Cameras", "Show where the photos were taken", togglePhotos);
  hint.textContent = "Drag to move, right drag to turn, scroll to zoom";
  foot.textContent = info.splats ? info.splats.toLocaleString() + " splats" : "";

  const size = new ResizeObserver(() => {
    const w = layer.clientWidth || 1, h = layer.clientHeight || 1;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  });
  size.observe(layer);
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
  return {
    camera, controls, renderer, spark, splats,
    close() {
      closed = true;
      size.disconnect();
      renderer.setAnimationLoop(null);
      controls.dispose();
      splats.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
