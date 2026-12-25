import { createRouter, createWebHashHistory } from 'vue-router'
import { PanelsTopLeft, ChartNoAxesCombined, FlaskConical, History, Activity } from 'lucide-vue-next'

export const pages = [
  { path: '/reconstruction', name: 'reconstruction', title: '重建工作台', icon: PanelsTopLeft, component: () => import('../views/ReconstructionView.vue') },
  { path: '/comparison', name: 'comparison', title: '算法评估', icon: ChartNoAxesCombined, component: () => import('../views/ComparisonView.vue') },
  { path: '/experiments', name: 'experiments', title: '实验中心', icon: FlaskConical, component: () => import('../ExperimentCenter.vue') },
  { path: '/training', name: 'training', title: '模型训练中心', icon: Activity, component: () => import('../TrainingCenter.vue') },
  { path: '/history', name: 'history', title: '历史任务', icon: History, component: () => import('../views/HistoryView.vue') },
]

// Hash URLs also work when FastAPI serves the production build as static files.
export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    ...pages.map(({ path, name, title, component }) => ({ path, name, component, meta: { title } })),
    { path: '/:pathMatch(.*)*', redirect: { name: 'reconstruction' } },
  ],
  scrollBehavior: () => ({ top: 0 }),
})
router.afterEach(to => {
  document.title = to.meta.title + ' · 数字碎片考古'
})
