; Tempest Tauri v2 NSIS installer hooks.
;
; Only the post-uninstall hook is customized: ask whether to wipe the
; per-user Tempest home (%LOCALAPPDATA%\Tempest). The app itself is
; installed per-user (installMode: currentUser), so this runs without UAC.
;
;   Yes -> delete %LOCALAPPDATA%\Tempest entirely (runtime, tools, logs,
;          state, cache, config, and downloaded .basalt models).
;   No  -> keep downloaded models under %LOCALAPPDATA%\Tempest\models\
;          and remove everything else (runtime, tools, logs, state,
;          cache, config.json, models.json, ui_state.json).

!macro NSIS_HOOK_POSTUNINSTALL
  StrCmp $LOCALAPPDATA "" hook_done

  MessageBox MB_YESNO|MB_ICONQUESTION "Delete all Tempest user data in $LOCALAPPDATA\Tempest?$\n$\nYes: remove everything, including downloaded .basalt models.$\nNo: keep downloaded models in $LOCALAPPDATA\Tempest\models\ and remove runtime, tools, logs, state, cache and config." IDYES hook_delete_all IDNO hook_keep_models

  hook_delete_all:
    RMDir /r "$LOCALAPPDATA\Tempest"
    Goto hook_done

  hook_keep_models:
    RMDir /r "$LOCALAPPDATA\Tempest\runtime"
    RMDir /r "$LOCALAPPDATA\Tempest\tools"
    RMDir /r "$LOCALAPPDATA\Tempest\logs"
    RMDir /r "$LOCALAPPDATA\Tempest\state"
    RMDir /r "$LOCALAPPDATA\Tempest\cache"
    Delete "$LOCALAPPDATA\Tempest\config.json"
    Delete "$LOCALAPPDATA\Tempest\models.json"
    Delete "$LOCALAPPDATA\Tempest\ui_state.json"
    ; %LOCALAPPDATA%\Tempest\models\ is intentionally left untouched.
    Goto hook_done

  hook_done:
!macroend
