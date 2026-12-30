// Light3D — 100% offline Three.js interactive studio viewport

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const BACKDROPS = {
  studio_dark: { bg: 0x111316, fog: 0x111316, gridMain: 0x353c45, gridSub: 0x1f242a },
  neutral_slate: { bg: 0x3b4046, fog: 0x3b4046, gridMain: 0x58606a, gridSub: 0x454b52 },
  light_clay: { bg: 0xd4d6d9, fog: 0xd4d6d9, gridMain: 0x9aa0a6, gridSub: 0xc2c5c8 },
};

export class StudioViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(36, 1, 0.01, 100);
    this.camera.position.set(1.35, 1.05, 1.65);

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      powerPreference: 'default',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    // Physically based studio reflections (zero external HDRI files required!)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.target.set(0, 0.45, 0);
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 12;
    this.controls.autoRotate = false;
    this.controls.autoRotateSpeed = 1.4;

    this.loader = new GLTFLoader();
    this.currentRoot = null;
    this.originalMaterials = new Map();
    this.wireOverlays = [];
    this.shadingMode = 'pbr';
    this.showWireOverlay = false;

    this._setupLights();
    this._setupStage();
    this._setupEmptyPlinth();
    this.setBackdrop('studio_dark');

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(canvas.parentElement || canvas);
    this.resize();

    this._raf = null;
    this._animate();
  }

  _setupLights() {
    const hemi = new THREE.HemisphereLight(0xf3f6fa, 0x30343a, 0.65);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfff4e6, 2.0);
    key.position.set(2.8, 4.2, 3.0);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 14;
    const d = 1.8;
    key.shadow.camera.left = -d;
    key.shadow.camera.right = d;
    key.shadow.camera.top = d;
    key.shadow.camera.bottom = -d;
    key.shadow.bias = -0.0005;
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xa7c4e8, 0.85);
    rim.position.set(-2.5, 2.4, -2.8);
    this.scene.add(rim);
  }

  _setupStage() {
    this.grid = new THREE.GridHelper(6, 24, 0x353c45, 0x1f242a);
    this.grid.position.y = 0;
    this.scene.add(this.grid);

    const shadowPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(10, 10),
      new THREE.ShadowMaterial({ opacity: 0.30 })
    );
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.position.y = -0.001;
    shadowPlane.receiveShadow = true;
    this.scene.add(shadowPlane);
  }

  _setupEmptyPlinth() {
    const group = new THREE.Group();
    const outer = new THREE.IcosahedronGeometry(0.36, 1);
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(outer),
      new THREE.LineBasicMaterial({ color: 0x454d58, transparent: true, opacity: 0.65 })
    );
    wire.position.y = 0.48;
    group.add(wire);

    const core = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.14, 0),
      new THREE.MeshStandardMaterial({
        color: 0xe08b3e,
        roughness: 0.35,
        metalness: 0.45,
        wireframe: false,
      })
    );
    core.position.y = 0.48;
    group.add(core);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.42, 0.435, 64),
      new THREE.MeshBasicMaterial({ color: 0x343b44, side: THREE.DoubleSide })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.003;
    group.add(ring);

    this.emptyPlinth = group;
    this.scene.add(group);
  }

  setBackdrop(key) {
    const cfg = BACKDROPS[key] || BACKDROPS.studio_dark;
    this.scene.background = new THREE.Color(cfg.bg);
    this.scene.fog = new THREE.Fog(cfg.fog, 5.5, 16);
    this.scene.remove(this.grid);
    this.grid.geometry.dispose();
    this.grid = new THREE.GridHelper(6, 24, cfg.gridMain, cfg.gridSub);
    this.grid.position.y = 0;
    this.scene.add(this.grid);
  }

  setTurntable(enabled) {
    this.controls.autoRotate = Boolean(enabled);
  }

  setWireOverlay(enabled) {
    this.showWireOverlay = Boolean(enabled);
    for (const w of this.wireOverlays) {
      w.visible = this.showWireOverlay && this.shadingMode !== 'wireframe';
    }
  }

  setShadingMode(mode) {
    this.shadingMode = mode;
    if (!this.currentRoot) return;

    this.currentRoot.traverse((child) => {
      if (!child.isMesh || child.userData.isWireOverlay) return;
      const orig = this.originalMaterials.get(child.uuid);
      if (mode === 'pbr' && orig) {
        child.material = orig;
      } else if (mode === 'clay') {
        child.material = new THREE.MeshStandardMaterial({
          color: 0xc9cdd2,
          roughness: 0.72,
          metalness: 0.04,
        });
      } else if (mode === 'normals') {
        child.material = new THREE.MeshNormalMaterial();
      } else if (mode === 'wireframe') {
        child.material = new THREE.MeshBasicMaterial({
          color: 0xe08b3e,
          wireframe: true,
        });
      }
    });
    this.setWireOverlay(this.showWireOverlay);
  }

  clearModel() {
    if (this.currentRoot) {
      this.scene.remove(this.currentRoot);
      this.currentRoot.traverse((child) => {
        if (child.geometry) child.geometry.dispose();
      });
      this.currentRoot = null;
    }
    this.originalMaterials.clear();
    this.wireOverlays = [];
    this.emptyPlinth.visible = true;
  }

  loadGLB(url) {
    return new Promise((resolve, reject) => {
      this.loader.load(
        url,
        (gltf) => {
          this.clearModel();
          this.emptyPlinth.visible = false;

          const root = gltf.scene;
          const meshes = [];
          root.traverse((child) => {
            if (child.isMesh) meshes.push(child);
          });

          for (const child of meshes) {
            child.castShadow = true;
            child.receiveShadow = true;
            if (!child.geometry.attributes.normal) {
              child.geometry.computeVertexNormals();
            }
            // Ensure textured PBR maps decode in sRGB and vertex colors display cleanly
            const mat = child.material;
            if (mat) {
              if (mat.map) {
                mat.map.colorSpace = THREE.SRGBColorSpace;
                mat.map.needsUpdate = true;
              }
              if (child.geometry.attributes.color && !mat.map) {
                mat.vertexColors = true;
              }
              mat.side = THREE.DoubleSide;
              this.originalMaterials.set(child.uuid, mat);
            }
            const wireMat = new THREE.MeshBasicMaterial({
              color: 0x0e1114,
              wireframe: true,
              transparent: true,
              opacity: 0.22,
              depthTest: true,
            });
            const overlay = new THREE.Mesh(child.geometry, wireMat);
            overlay.userData.isWireOverlay = true;
            overlay.visible = this.showWireOverlay && this.shadingMode !== 'wireframe';
            overlay.scale.setScalar(1.001);
            child.add(overlay);
            this.wireOverlays.push(overlay);
          }

          this.currentRoot = root;
          this.scene.add(root);
          this.setShadingMode(this.shadingMode);
          this.setCameraPreset('three_quarter');
          resolve(root);
        },
        undefined,
        (err) => reject(err)
      );
    });
  }

  setCameraPreset(preset) {
    let center = new THREE.Vector3(0, 0.45, 0);
    let dist = 1.95;

    if (this.currentRoot) {
      const box = new THREE.Box3().setFromObject(this.currentRoot);
      const size = box.getSize(new THREE.Vector3());
      center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 0.2);
      dist = maxDim * 1.95;
    }

    const dirs = {
      three_quarter: new THREE.Vector3(0.68, 0.42, 0.88),
      front: new THREE.Vector3(0, 0.08, 1),
      back: new THREE.Vector3(0, 0.08, -1),
      left: new THREE.Vector3(-1, 0.08, 0),
      right: new THREE.Vector3(1, 0.08, 0),
      top: new THREE.Vector3(0, 1, 0.08),
      reset: new THREE.Vector3(0.68, 0.42, 0.88),
    };
    const dir = (dirs[preset] || dirs.three_quarter).clone().normalize();
    this.camera.position.copy(center).addScaledVector(dir, dist);
    this.controls.target.copy(center);
    this.controls.update();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _animate() {
    this._raf = requestAnimationFrame(() => this._animate());
    if (this.emptyPlinth.visible) {
      this.emptyPlinth.rotation.y += 0.004;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
