import React, { useEffect, useMemo, useState } from 'react';
import {
  FolderKanban,
  X,
  Plus,
  BookmarkPlus,
  Trash2,
  Users,
  BarChart3,
  LogOut,
  Loader2,
  ArrowUpRight,
  AlertTriangle,
  UserPlus,
  Shield,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import { useAccessibleDialog } from '../hooks/useAccessibleDialog';
import { useToast } from './ToastProvider';
import type {
  AdminUsageSummary,
  AuthUser,
  InterventionType,
  VariantPredictionResponse,
  Workspace,
  WorkspaceItem,
  WorkspaceMember,
} from '../types/api';

interface WorkspaceDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  user: AuthUser | null;
  onOpenAuth: () => void;
  onLogout: () => void;
  currentPrediction: VariantPredictionResponse | null;
  selectedCellStateId: string;
  activeIntervention: InterventionType;
  onLoadSnapshot: (
    prediction: VariantPredictionResponse,
    cellStateId?: string,
    intervention?: InterventionType
  ) => void;
}

export const WorkspaceDrawer: React.FC<WorkspaceDrawerProps> = ({
  isOpen,
  onClose,
  user,
  onOpenAuth,
  onLogout,
  currentPrediction,
  selectedCellStateId,
  activeIntervention,
  onLoadSnapshot,
}) => {
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWsId, setActiveWsId] = useState<string>('');
  const [items, setItems] = useState<WorkspaceItem[]>([]);
  const [members, setMembers] = useState<WorkspaceMember[]>([]);
  const [showMembers, setShowMembers] = useState(false);
  const [inviteEmail, setInviteEmail] = useState('');
  const [inviteRole, setInviteRole] = useState<'editor' | 'viewer'>('editor');

  const [loading, setLoading] = useState(false);
  const [mutating, setMutating] = useState(false);
  const [newWsName, setNewWsName] = useState('');
  const [isTeamShared, setIsTeamShared] = useState(false);
  const [saveNotes, setSaveNotes] = useState('');
  const [adminUsage, setAdminUsage] = useState<AdminUsageSummary | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const dialogRef = useAccessibleDialog(isOpen, onClose);
  const { showToast } = useToast();

  useEffect(() => {
    if (!isOpen || !user) return;
    let mounted = true;
    setLoading(true);
    setErrorMsg(null);

    apiClient
      .listWorkspaces()
      .then((list) => {
        if (!mounted) return;
        setWorkspaces(list);
        setActiveWsId((curr) => {
          if (curr && list.some((w) => w.workspace_id === curr)) return curr;
          return list[0]?.workspace_id ?? '';
        });
      })
      .catch((err) => {
        if (!mounted) return;
        setErrorMsg(err instanceof Error ? err.message : '無法載入工作區清單');
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });

    if (user.role === 'admin') {
      apiClient
        .getAdminUsage()
        .then((res) => {
          if (mounted) setAdminUsage(res);
        })
        .catch(() => {
          if (mounted) setAdminUsage(null);
        });
    }

    return () => {
      mounted = false;
    };
  }, [isOpen, user]);

  useEffect(() => {
    if (!isOpen || !user || !activeWsId) return;
    let mounted = true;
    apiClient
      .listWorkspaceItems(activeWsId)
      .then((res) => {
        if (mounted) setItems(res);
      })
      .catch((err) => {
        if (mounted) {
          setItems([]);
          setErrorMsg(err instanceof Error ? err.message : '無法載入工作區項目');
        }
      });

    apiClient
      .listWorkspaceMembers(activeWsId)
      .then((list) => {
        if (mounted) setMembers(list);
      })
      .catch(() => {
        if (mounted) setMembers([]);
      });

    return () => {
      mounted = false;
    };
  }, [isOpen, user, activeWsId]);

  const activeWs = useMemo(
    () => workspaces.find((w) => w.workspace_id === activeWsId) ?? null,
    [workspaces, activeWsId]
  );

  const effectiveRole: 'owner' | 'editor' | 'viewer' = useMemo(() => {
    if (!user || !activeWs) return 'viewer';
    if (user.role === 'admin' || activeWs.owner_user_id === user.user_id) return 'owner';
    if (activeWs.user_role === 'owner' || activeWs.user_role === 'editor') {
      return activeWs.user_role;
    }
    const matched = members.find((m) => m.user_id === user.user_id);
    if (matched?.role === 'owner' || matched?.role === 'editor') return matched.role;
    return 'viewer';
  }, [user, activeWs, members]);

  const canWrite = effectiveRole === 'owner' || effectiveRole === 'editor';
  const canManageMembers = effectiveRole === 'owner';

  if (!isOpen) return null;

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newWsName.trim() || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      const created = await apiClient.createWorkspace({
        name: newWsName.trim(),
        is_team_shared: isTeamShared,
      });
      setWorkspaces((prev) => [created, ...prev]);
      setActiveWsId(created.workspace_id);
      setNewWsName('');
      showToast(`已建立工作區「${created.name}」`, 'success');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '建立工作區失敗');
    } finally {
      setMutating(false);
    }
  };

  const handleDeleteWorkspace = async () => {
    if (!activeWs || !canManageMembers || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      await apiClient.deleteWorkspace(activeWs.workspace_id);
      const remaining = workspaces.filter((w) => w.workspace_id !== activeWs.workspace_id);
      setWorkspaces(remaining);
      setActiveWsId(remaining[0]?.workspace_id ?? '');
      setItems([]);
      setMembers([]);
      showToast(`已刪除工作區「${activeWs.name}」`, 'info');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '刪除工作區失敗');
    } finally {
      setMutating(false);
    }
  };

  const handleInviteMember = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWsId || !inviteEmail.trim() || !canManageMembers || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      const added = await apiClient.addWorkspaceMember(activeWsId, {
        email: inviteEmail.trim(),
        role: inviteRole,
      });
      setMembers((prev) => [...prev.filter((m) => m.user_id !== added.user_id), added]);
      setInviteEmail('');
      showToast(`已邀請 ${inviteEmail.trim()} (${inviteRole})`, 'success');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '邀請成員失敗');
    } finally {
      setMutating(false);
    }
  };

  const handleRemoveMember = async (targetUserId: string) => {
    if (!activeWsId || !canManageMembers || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      await apiClient.removeWorkspaceMember(activeWsId, targetUserId);
      setMembers((prev) => prev.filter((m) => m.user_id !== targetUserId));
      showToast('已移除工作區成員', 'info');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '移除成員失敗');
    } finally {
      setMutating(false);
    }
  };

  const handleSaveCurrent = async () => {
    if (!activeWsId || !currentPrediction || !canWrite || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      const saved = await apiClient.addWorkspaceItem(activeWsId, {
        title: `${currentPrediction.target_gene.symbol} · ${currentPrediction.variant.rsid ?? currentPrediction.variant.variant_id}`,
        gene_symbol: currentPrediction.target_gene.symbol,
        variant_id: currentPrediction.variant.variant_id,
        cell_state_id: selectedCellStateId,
        direction: currentPrediction.target_gene.direction,
        notes: saveNotes.trim() || currentPrediction.summary.headline,
        snapshot: {
          prediction: currentPrediction,
          selectedCellStateId,
          activeIntervention,
        },
      });
      setItems((prev) => [saved, ...prev]);
      setWorkspaces((prev) =>
        prev.map((w) => (w.workspace_id === activeWsId ? { ...w, item_count: w.item_count + 1 } : w))
      );
      setSaveNotes('');
      showToast(`已儲存 ${currentPrediction.target_gene.symbol} 至工作區`, 'success');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '儲存至工作區失敗（請確認寫入權限）');
    } finally {
      setMutating(false);
    }
  };

  const handleDeleteItem = async (itemId: string) => {
    if (!activeWsId || !canWrite || mutating) return;
    setMutating(true);
    setErrorMsg(null);
    try {
      await apiClient.deleteWorkspaceItem(activeWsId, itemId);
      setItems((prev) => prev.filter((it) => it.item_id !== itemId));
      setWorkspaces((prev) =>
        prev.map((w) =>
          w.workspace_id === activeWsId ? { ...w, item_count: Math.max(0, w.item_count - 1) } : w
        )
      );
      showToast('已移除收藏項目', 'info');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '刪除項目失敗（僅擁有者或編輯者可刪除）');
    } finally {
      setMutating(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="workspace-drawer-title"
        tabIndex={-1}
        className="flex h-full w-full max-w-lg flex-col border-l border-slate-800 bg-[#0B1120] shadow-2xl focus:outline-none"
      >
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <FolderKanban className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 id="workspace-drawer-title" className="text-sm font-bold text-slate-100">
                研究工作區與團隊協作
              </h2>
              <p className="text-[11px] text-slate-400">
                {user
                  ? `${user.display_name} (${user.email}) · 角色: ${user.role}`
                  : '登入後可跨裝置保存靶點分析並共享給團隊'}
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            {user && (
              <button
                type="button"
                onClick={onLogout}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
              >
                <LogOut className="h-3 w-3" />
                <span>登出</span>
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="關閉研究工作區抽屜"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5">
          {errorMsg && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
            >
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}

          {!user ? (
            <div className="rounded-2xl border border-slate-800 bg-[#0F172A] p-6 text-center">
              <Users className="mx-auto h-10 w-10 text-cyan-400" />
              <h3 className="mt-3 text-sm font-bold text-slate-100">建立您的藥物靶點研究工作區</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                訪客無需登入即可完整瀏覽與分析；註冊免費研究員帳號可獲得個人與團隊共用工作區以及 60 次/分鐘高配額。
              </p>
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onOpenAuth();
                }}
                className="mt-4 rounded-xl bg-cyan-500 px-5 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-400"
              >
                立即登入或免費註冊
              </button>
            </div>
          ) : (
            <>
              {/* Workspace Selector & Role Badge */}
              <div className="rounded-xl border border-slate-800 bg-[#0F172A] p-3.5">
                <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-300">
                  <div className="flex items-center gap-2">
                    <span>選擇研究工作區</span>
                    {activeWs && (
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-bold uppercase ${
                          effectiveRole === 'owner'
                            ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                            : effectiveRole === 'editor'
                              ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                              : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                        }`}
                      >
                        <Shield className="h-2.5 w-2.5" />
                        {effectiveRole}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5">
                    {loading && <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />}
                    {activeWs && canManageMembers && workspaces.length > 1 && (
                      <button
                        type="button"
                        disabled={mutating}
                        onClick={() => void handleDeleteWorkspace()}
                        className="rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                        title="刪除此工作區"
                        aria-label="刪除此工作區"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                <select
                  value={activeWsId}
                  onChange={(e) => setActiveWsId(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
                >
                  {workspaces.map((ws) => (
                    <option key={ws.workspace_id} value={ws.workspace_id}>
                      {ws.is_team_shared ? '[團隊共享] ' : '[個人] '}
                      {ws.name} ({ws.item_count} 筆)
                    </option>
                  ))}
                </select>

                <form onSubmit={handleCreateWorkspace} className="mt-2.5 flex items-center gap-2">
                  <input
                    type="text"
                    value={newWsName}
                    onChange={(e) => setNewWsName(e.target.value)}
                    placeholder="新增工作區名稱..."
                    className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                  />
                  <label className="flex items-center gap-1 text-[11px] text-slate-300">
                    <input
                      type="checkbox"
                      checked={isTeamShared}
                      onChange={(e) => setIsTeamShared(e.target.checked)}
                    />
                    <span>團隊</span>
                  </label>
                  <button
                    type="submit"
                    disabled={mutating || !newWsName.trim()}
                    className="inline-flex items-center gap-1 rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>建立</span>
                  </button>
                </form>

                {/* Collapsible Team Member RBAC Panel */}
                {activeWs && (
                  <div className="mt-3 border-t border-slate-800 pt-2.5">
                    <button
                      type="button"
                      onClick={() => setShowMembers((v) => !v)}
                      className="flex w-full items-center justify-between text-[11px] font-semibold text-cyan-300 hover:underline"
                    >
                      <span className="inline-flex items-center gap-1.5">
                        <Users className="h-3.5 w-3.5" />
                        <span>團隊成員管理 ({members.length})</span>
                      </span>
                      {showMembers ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                    </button>

                    {showMembers && (
                      <div className="mt-2 space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5 text-[11px]">
                        {canManageMembers && (
                          <form onSubmit={handleInviteMember} className="flex flex-wrap gap-1.5">
                            <input
                              type="email"
                              required
                              value={inviteEmail}
                              onChange={(e) => setInviteEmail(e.target.value)}
                              placeholder="輸入已註冊成員 Email..."
                              className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                            />
                            <select
                              value={inviteRole}
                              onChange={(e) => setInviteRole(e.target.value as 'editor' | 'viewer')}
                              className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                            >
                              <option value="editor">Editor</option>
                              <option value="viewer">Viewer</option>
                            </select>
                            <button
                              type="submit"
                              disabled={mutating || !inviteEmail.trim()}
                              className="inline-flex items-center gap-1 rounded bg-cyan-500 px-2.5 py-1 font-bold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
                            >
                              <UserPlus className="h-3 w-3" />
                              <span>邀請</span>
                            </button>
                          </form>
                        )}

                        {members.length === 0 ? (
                          <div className="text-slate-500">目前僅有工作區擁有者。</div>
                        ) : (
                          <div className="space-y-1">
                            {members.map((m) => (
                              <div
                                key={m.user_id}
                                className="flex items-center justify-between rounded bg-slate-900/70 px-2 py-1"
                              >
                                <div className="min-w-0 truncate">
                                  <span className="font-semibold text-slate-200">
                                    {m.display_name || m.user_id}
                                  </span>
                                  {m.email && (
                                    <span className="ml-1.5 text-[10px] text-slate-400">
                                      ({m.email})
                                    </span>
                                  )}
                                </div>
                                <div className="flex items-center gap-1.5">
                                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-genomic text-[10px] uppercase text-cyan-300">
                                    {m.role}
                                  </span>
                                  {canManageMembers && m.user_id !== activeWs.owner_user_id && (
                                    <button
                                      type="button"
                                      disabled={mutating}
                                      onClick={() => void handleRemoveMember(m.user_id)}
                                      className="text-slate-500 hover:text-rose-300"
                                      title="移除成員"
                                    >
                                      <X className="h-3.5 w-3.5" />
                                    </button>
                                  )}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Save Current Prediction */}
              {currentPrediction && (
                <div className="rounded-xl border border-emerald-500/35 bg-emerald-500/5 p-3.5">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-bold text-emerald-300">
                      收藏目前分析：{currentPrediction.target_gene.symbol} (
                      {currentPrediction.variant.rsid ?? currentPrediction.variant.variant_id})
                    </span>
                  </div>
                  {!canWrite ? (
                    <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-2 text-[11px] text-amber-200">
                      唯讀模式（Viewer）：僅工作區 Owner 或 Editor 可收藏或刪除項目。
                    </div>
                  ) : (
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={saveNotes}
                        onChange={(e) => setSaveNotes(e.target.value)}
                        placeholder="加上實驗筆記或審查備註（選填）..."
                        className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                      />
                      <button
                        type="button"
                        disabled={mutating || !activeWsId}
                        onClick={() => void handleSaveCurrent()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                      >
                        <BookmarkPlus className="h-3.5 w-3.5" />
                        <span>儲存</span>
                      </button>
                    </div>
                  )}
                </div>
              )}

              {/* Saved Items List */}
              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-400">
                  工作區已保存標的 ({items.length})
                </div>
                {items.length === 0 ? (
                  <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-center text-xs text-slate-500">
                    此工作區尚無收藏靶點，點擊上方「儲存」即可保留完整分析快照。
                  </div>
                ) : (
                  items.map((it) => (
                    <div
                      key={it.item_id}
                      className="rounded-xl border border-slate-800 bg-[#0F172A] p-3 text-xs"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <div className="font-bold text-slate-100">{it.title}</div>
                          <div className="mt-0.5 font-genomic text-[11px] text-cyan-300">
                            {it.gene_symbol} · {it.cell_state_id} · {it.direction}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              if (it.snapshot?.prediction) {
                                onLoadSnapshot(
                                  it.snapshot.prediction,
                                  it.snapshot.selectedCellStateId,
                                  it.snapshot.activeIntervention
                                );
                                onClose();
                              }
                            }}
                            className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1 text-[11px] font-semibold text-cyan-200 hover:bg-cyan-500/20"
                          >
                            <span>載入</span>
                            <ArrowUpRight className="h-3 w-3" />
                          </button>
                          <button
                            type="button"
                            disabled={mutating || !canWrite}
                            onClick={() => void handleDeleteItem(it.item_id)}
                            className="rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40"
                            title={canWrite ? '刪除' : '唯讀模式不可刪除'}
                            aria-label={`刪除 ${it.title}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                      {it.notes && <p className="mt-1.5 text-[11px] text-slate-400">{it.notes}</p>}
                    </div>
                  ))
                )}
              </div>

              {/* Admin Usage Panel */}
              {user.role === 'admin' && adminUsage && (
                <div className="rounded-xl border border-amber-500/35 bg-amber-500/5 p-3.5 text-xs">
                  <div className="mb-2 flex items-center gap-1.5 font-bold text-amber-300">
                    <BarChart3 className="h-4 w-4" />
                    <span>管理員系統用量與快取監控</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded bg-slate-950/70 px-2.5 py-1.5">
                      總分析請求：<strong className="text-slate-100">{adminUsage.total_requests}</strong>
                    </div>
                    <div className="rounded bg-slate-950/70 px-2.5 py-1.5">
                      SDK 真實快取：<strong className="text-cyan-300">{adminUsage.live_cache_entries}</strong>
                    </div>
                    <div className="rounded bg-slate-950/70 px-2.5 py-1.5">
                      註冊研究員：<strong className="text-emerald-300">{adminUsage.users_count}</strong>
                    </div>
                    <div className="rounded bg-slate-950/70 px-2.5 py-1.5">
                      公開分享連結：<strong className="text-amber-300">{adminUsage.shares_count}</strong>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
