use keyring::Entry;
use rand::rngs::OsRng;
use rand::RngCore;
use serde::Serialize;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, RunEvent, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const KEYRING_SERVICE: &str = "com.clipforge.desktop";

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendConfig {
    pub base_url: String,
    pub token: String,
    pub port: u16,
}

struct SidecarState {
    config: BackendConfig,
    child: Mutex<Option<Child>>,
}

impl SidecarState {
    fn set_child(&self, child: Child) {
        if let Ok(mut guard) = self.child.lock() {
            *guard = Some(child);
        }
    }

    fn terminate_child(&self) {
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

impl Drop for SidecarState {
    fn drop(&mut self) {
        self.terminate_child();
    }
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn allocate_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0")
        .expect("Failed to bind ephemeral loopback port on 127.0.0.1");
    listener
        .local_addr()
        .expect("Failed to read bound loopback address")
        .port()
}

fn spawn_backend_sidecar(
    port: u16,
    token: &str,
    resource_dir: Option<PathBuf>,
) -> Result<Child, String> {
    #[cfg(debug_assertions)]
    {
        let _ = resource_dir;
        let python = if cfg!(target_os = "windows") {
            "python"
        } else {
            "python3"
        };
        let mut cmd = Command::new(python);
        cmd.args([
            "-m",
            "backend.main",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .env("CLIPFORGE_SESSION_TOKEN", token)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.spawn()
            .map_err(|e| format!("Failed to spawn Python dev backend: {e}"))
    }

    #[cfg(not(debug_assertions))]
    {
        let exe_dir = std::env::current_exe()
            .map_err(|e| format!("Failed to locate executable directory: {e}"))?
            .parent()
            .ok_or_else(|| "Missing executable parent directory".to_string())?
            .to_path_buf();

        let ext = if cfg!(target_os = "windows") { ".exe" } else { "" };
        let sidecar_bin = format!("clipforge-backend{ext}");

        // Prefer PyInstaller --onedir runtime bundled in Tauri resources
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(res_dir) = resource_dir {
            candidates.push(
                res_dir
                    .join("binaries")
                    .join("clipforge-backend-runtime")
                    .join(&sidecar_bin),
            );
            candidates.push(res_dir.join("clipforge-backend-runtime").join(&sidecar_bin));
        }
        candidates.push(exe_dir.join("clipforge-backend-runtime").join(&sidecar_bin));
        candidates.push(exe_dir.join(&sidecar_bin));

        let sidecar_path = candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| "Bundled clipforge-backend binary not found".to_string())?;

        let mut cmd = Command::new(sidecar_path);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .env("CLIPFORGE_SESSION_TOKEN", token)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        for (env_key, bin_base) in [
            ("CLIPFORGE_FFMPEG_BIN", "ffmpeg"),
            ("CLIPFORGE_FFPROBE_BIN", "ffprobe"),
            ("CLIPFORGE_YT_DLP_BIN", "yt-dlp"),
        ] {
            let p = exe_dir.join(format!("{bin_base}{ext}"));
            if p.is_file() {
                cmd.env(env_key, p);
            }
        }

        cmd.spawn()
            .map_err(|e| format!("Failed to spawn bundled sidecar: {e}"))
    }
}

#[tauri::command]
fn get_backend_config(state: State<'_, SidecarState>) -> BackendConfig {
    state.config.clone()
}

#[tauri::command]
fn save_secret(key: String, value: String) -> Result<(), String> {
    let entry = Entry::new(KEYRING_SERVICE, &key).map_err(|e| e.to_string())?;
    entry.set_password(&value).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_secret(key: String) -> Result<Option<String>, String> {
    let entry = Entry::new(KEYRING_SERVICE, &key).map_err(|e| e.to_string())?;
    match entry.get_password() {
        Ok(val) => Ok(Some(val)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
fn delete_secret(key: String) -> Result<(), String> {
    let entry = Entry::new(KEYRING_SERVICE, &key).map_err(|e| e.to_string())?;
    match entry.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let port = allocate_ephemeral_port();
    let token = generate_session_token();

    let state = SidecarState {
        config: BackendConfig {
            base_url: format!("http://127.0.0.1:{port}"),
            token: token.clone(),
            port,
        },
        child: Mutex::new(None),
    };

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(state)
        .setup(move |app| {
            let res_dir = app.path().resource_dir().ok();
            if let Ok(child) = spawn_backend_sidecar(port, &token, res_dir) {
                let sidecar: State<'_, SidecarState> = app.state();
                sidecar.set_child(child);
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_config,
            save_secret,
            get_secret,
            delete_secret
        ])
        .build(tauri::generate_context!())
        .expect("error while building ClipForge Tauri application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. } | RunEvent::Exit) {
            let sidecar: State<'_, SidecarState> = app_handle.state();
            sidecar.terminate_child();
        }
    });
}
