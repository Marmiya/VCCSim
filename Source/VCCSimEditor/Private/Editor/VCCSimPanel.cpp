/*
* Copyright (C) 2025 Visual Computing Research Center, Shenzhen University
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
*/

#include "Editor/VCCSimPanel.h"
#include "Utils/VCCSimUIHelpers.h"
#include "Editor/Panels/VCCSimPanelPointCloud.h"
#include "Editor/Panels/VCCSimPanelSelection.h"
#include "Editor/Panels/VCCSimPanelPathImageCapture.h"
#include "Editor/Panels/VCCSimPanelSceneAnalysis.h"
#include "Editor/UnrealEd/Public/Selection.h"
#include "Editor.h"
#include "Pawns/FlashPawn.h"
#include "Utils/VCCSimConfigManager.h"
#include "Misc/Paths.h"
#include "Styling/AppStyle.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/Layout/SWidgetSwitcher.h"
#include "Widgets/Layout/SWrapBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"

SVCCSimPanel::~SVCCSimPanel()
{
    SavePanelState();

    // Detach all Slate child widgets BEFORE destroying sub-panel managers whose members
    // are referenced by widget lambdas (e.g. bool& bExpanded, [this] bindings).
    ChildSlot.DetachWidget();

    if (MapOpenedHandle.IsValid())
    {
        FEditorDelegates::OnMapOpened.Remove(MapOpenedHandle);
        MapOpenedHandle.Reset();
    }

    if (GEditor && GEditor->GetSelectedActors())
    {
        GEditor->GetSelectedActors()->SelectionChangedEvent.RemoveAll(this);
    }

    if (PathImageCaptureManager.IsValid())
    {
        PathImageCaptureManager->Cleanup();
        PathImageCaptureManager.Reset();
    }
    if (SceneAnalysisManager.IsValid())
    {
        SceneAnalysisManager->Cleanup();
        SceneAnalysisManager.Reset();
    }
    if (PointCloudManager.IsValid())
    {
        PointCloudManager->Cleanup();
        PointCloudManager.Reset();
    }
    if (SelectionManager.IsValid())
    {
        SelectionManager->Cleanup();
        SelectionManager.Reset();
    }
}

void SVCCSimPanel::Construct(const FArguments& InArgs)
{
    if (GEditor && GEditor->GetSelectedActors())
    {
        GEditor->GetSelectedActors()->SelectionChangedEvent.AddSP(
            SharedThis(this), &SVCCSimPanel::OnSelectionChanged);
    }
    MapOpenedHandle = FEditorDelegates::OnMapOpened.AddSP(
        SharedThis(this), &SVCCSimPanel::OnMapOpened);

    LoadLogoImages();

    PointCloudManager = MakeShared<FVCCSimPanelPointCloud>();
    PointCloudManager->Initialize();

    SelectionManager = MakeShared<FVCCSimPanelSelection>();
    SelectionManager->Initialize();

    PathImageCaptureManager = MakeShared<FVCCSimPanelPathImageCapture>();
    PathImageCaptureManager->Initialize();
    PathImageCaptureManager->SetSelectionManager(SelectionManager);

    SceneAnalysisManager = MakeShared<FVCCSimPanelSceneAnalysis>();
    SceneAnalysisManager->Initialize(SelectionManager);

    // Load persisted configuration into manager state BEFORE creating UI widgets so initial
    // widget values, expanded flags, and active tab match saved config in a single pass.
    LoadPanelState();
    CreateMainLayout();

    if (SelectionManager.IsValid())
    {
        SelectionManager->AutoSelectFlashPawn();
        SelectionManager->AutoSelectLookAtPath();
    }

    RegisterActiveTimer(5.f, FWidgetActiveTimerDelegate::CreateSP(
        this, &SVCCSimPanel::AutoSavePanelState));
}

void SVCCSimPanel::OnMapOpened(const FString& /*Filename*/, bool /*bAsTemplate*/)
{
    if (PathImageCaptureManager.IsValid())
    {
        PathImageCaptureManager->OnMapChanged();
    }
    if (SelectionManager.IsValid())
    {
        SelectionManager->OnMapChanged();
    }
    if (SceneAnalysisManager.IsValid())
    {
        SceneAnalysisManager->OnMapChanged();
    }
    if (PointCloudManager.IsValid())
    {
        PointCloudManager->OnMapChanged();
    }
}

EActiveTimerReturnType SVCCSimPanel::AutoSavePanelState(double, float)
{
    SavePanelState();
    return EActiveTimerReturnType::Continue;
}

void SVCCSimPanel::OnSelectionChanged(UObject* Object)
{
    if (!SelectionManager.IsValid() || !GEditor) return;

    USelection* Selection = GEditor->GetSelectedActors();
    if (Selection && Selection->Num() > 0)
    {
        if (AActor* Actor = Cast<AActor>(Selection->GetSelectedObject(0)))
        {
            SelectionManager->HandleActorSelection(Actor);
        }
    }
}

void SVCCSimPanel::LoadLogoImages()
{
    const FString PluginDir = FPaths::Combine(FPaths::ProjectPluginsDir(), TEXT("VCCSim"));
    const FString VCCLogoPath = FPaths::Combine(PluginDir, TEXT("image/Logo/vcc.png"));

    if (FPaths::FileExists(VCCLogoPath))
    {
        VCCLogoBrush = MakeShareable(new FSlateDynamicImageBrush(
            FName(*VCCLogoPath),
            FVector2D(34, 34),
            FColor(255, 255, 255, 255)));
    }
}

void SVCCSimPanel::CreateMainLayout()
{
    TSharedRef<SWidget> ToolsContent = SNew(SVerticalBox)
        + SVerticalBox::Slot()
        .AutoHeight()
        .Padding(FMargin(0.f, 0.f, 0.f, 8.f))
        [
            SceneAnalysisManager.IsValid()
                ? SceneAnalysisManager->CreateSceneAnalysisPanel()
                : SNew(STextBlock).Text(FText::FromString(TEXT("Scene Analysis Manager not initialized")))
        ]
        + SVerticalBox::Slot()
        .AutoHeight()
        [
            PointCloudManager.IsValid()
                ? PointCloudManager->CreatePointCloudPanel()
                : SNew(STextBlock).Text(FText::FromString(TEXT("Point Cloud Manager not initialized")))
        ];

    ChildSlot
    [
        SNew(SBorder)
        .BorderImage(FVCCSimUIHelpers::GetCanvasBrush())
        .Padding(0)
        [
            SNew(SVerticalBox)

            // Persistent compact brand header
            + SVerticalBox::Slot()
            .AutoHeight()
            [
                CreateHeaderBar()
            ]

            + SVerticalBox::Slot()
            .AutoHeight()
            [
                FVCCSimUIHelpers::CreateSeparator()
            ]

            // Live rig summary strip + segmented navigation
            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(FMargin(10.f, 8.f, 10.f, 4.f))
            [
                CreateStatusStrip()
            ]

            + SVerticalBox::Slot()
            .AutoHeight()
            .Padding(FMargin(10.f, 4.f, 10.f, 6.f))
            [
                CreateSegmentedNavBar()
            ]

            // Active tab viewport
            + SVerticalBox::Slot()
            .FillHeight(1.0f)
            [
                SNew(SWidgetSwitcher)
                .WidgetIndex_Lambda([this]() { return ActiveTabIndex; })

                // Tab 0: Setup (Pawn, Cameras & Resolution, Targets, Ground, LookAt)
                + SWidgetSwitcher::Slot()
                [
                    WrapInScrollTab(
                        SelectionManager.IsValid()
                            ? SelectionManager->CreateSelectionPanel()
                            : SNew(STextBlock).Text(FText::FromString(TEXT("Selection Manager not initialized"))))
                ]

                // Tab 1: Capture (Path, Pose Preview, Lighting, Dataset Capture)
                + SWidgetSwitcher::Slot()
                [
                    WrapInScrollTab(
                        PathImageCaptureManager.IsValid()
                            ? PathImageCaptureManager->CreatePathImageCapturePanel()
                            : SNew(STextBlock).Text(FText::FromString(TEXT("PathImageCapture Manager not initialized"))))
                ]

                // Tab 2: Tools (Scene Analysis & Point Cloud)
                + SWidgetSwitcher::Slot()
                [
                    WrapInScrollTab(ToolsContent)
                ]
            ]
        ]
    ];
}

TSharedRef<SWidget> SVCCSimPanel::WrapInScrollTab(TSharedRef<SWidget> Content)
{
    return SNew(SScrollBox)
        .ScrollBarAlwaysVisible(false)
        .AllowOverscroll(EAllowOverscroll::No)
        .ScrollBarThickness(FVector2D(6.0f, 6.0f))
        + SScrollBox::Slot()
        .Padding(FMargin(10.f, 2.f, 10.f, 12.f))
        [
            Content
        ];
}

TSharedRef<SWidget> SVCCSimPanel::CreateHeaderBar()
{
    return SNew(SBorder)
        .BorderImage(FVCCSimUIHelpers::GetHeaderBrush())
        .Padding(FMargin(12.f, 8.f))
        [
            SNew(SHorizontalBox)

            + SHorizontalBox::Slot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(FMargin(0.f, 0.f, 9.f, 0.f))
            [
                SNew(SBox)
                .WidthOverride(34.f)
                .HeightOverride(34.f)
                [
                    SNew(SImage)
                    .Image_Lambda([this]()
                    {
                        return VCCLogoBrush.IsValid() ? VCCLogoBrush.Get() : FAppStyle::GetBrush("NoBrush");
                    })
                ]
            ]

            + SHorizontalBox::Slot()
            .FillWidth(1.0f)
            .VAlign(VAlign_Center)
            [
                SNew(SVerticalBox)
                + SVerticalBox::Slot()
                .AutoHeight()
                [
                    SNew(SHorizontalBox)
                    + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
                    [
                        SNew(STextBlock)
                        .Text(FText::FromString(TEXT("VCCSim")))
                        .Font(FVCCSimUIHelpers::FontTitle())
                        .ColorAndOpacity(FVCCSimUIHelpers::ColorTextPrimary())
                    ]
                    + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(FMargin(6.f, 0.f, 0.f, 0.f))
                    [
                        SNew(SBorder)
                        .BorderImage(FVCCSimUIHelpers::GetPillAccentBrush())
                        .Padding(FMargin(5.f, 1.f))
                        [
                            SNew(STextBlock)
                            .Text(FText::FromString(TEXT("STUDIO")))
                            .Font(FCoreStyle::GetDefaultFontStyle("Bold", 6.8f))
                            .ColorAndOpacity(FVCCSimUIHelpers::ColorAccent())
                        ]
                    ]
                ]
                + SVerticalBox::Slot()
                .AutoHeight()
                .Padding(FMargin(0.f, 1.f, 0.f, 0.f))
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(TEXT("Visual Computing · SZU")))
                    .Font(FVCCSimUIHelpers::FontMicroLabel())
                    .ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted())
                ]
            ]

            + SHorizontalBox::Slot()
            .AutoWidth()
            .VAlign(VAlign_Center)
            .Padding(FMargin(6.f, 0.f, 0.f, 0.f))
            [
                FVCCSimUIHelpers::CreateStatusBadge(
                    [this]() -> FText
                    {
                        if (PathImageCaptureManager.IsValid() &&
                            (PathImageCaptureManager->IsAutoCaptureInProgress() ||
                             PathImageCaptureManager->IsDatasetCaptureInProgress()))
                        {
                            return FText::FromString(TEXT("Capturing"));
                        }
                        if (SelectionManager.IsValid() && SelectionManager->GetSelectedFlashPawn().IsValid())
                        {
                            return SelectionManager->HasAnyActiveCamera()
                                ? FText::FromString(TEXT("Ready"))
                                : FText::FromString(TEXT("No Cam"));
                        }
                        return FText::FromString(TEXT("No Pawn"));
                    },
                    [this]() -> FLinearColor
                    {
                        if (PathImageCaptureManager.IsValid() &&
                            (PathImageCaptureManager->IsAutoCaptureInProgress() ||
                             PathImageCaptureManager->IsDatasetCaptureInProgress()))
                        {
                            return FVCCSimUIHelpers::ColorAccent();
                        }
                        if (SelectionManager.IsValid() &&
                            SelectionManager->GetSelectedFlashPawn().IsValid() &&
                            SelectionManager->HasAnyActiveCamera())
                        {
                            return FVCCSimUIHelpers::ColorSuccess();
                        }
                        return FVCCSimUIHelpers::ColorAmber();
                    })
            ]
        ];
}

TSharedRef<SWidget> SVCCSimPanel::CreateStatusStrip()
{
    auto MakeStatItem = [](TFunction<FText()> TextFn, FLinearColor Color) -> TSharedRef<SWidget>
    {
        return SNew(STextBlock)
            .Text_Lambda([TextFn]() { return TextFn(); })
            .Font(FVCCSimUIHelpers::FontMono())
            .ColorAndOpacity(Color);
    };

    auto MakeDot = []() -> TSharedRef<SWidget>
    {
        return SNew(STextBlock)
            .Text(FText::FromString(TEXT("·")))
            .Font(FVCCSimUIHelpers::FontMono())
            .ColorAndOpacity(FVCCSimUIHelpers::ColorTextMuted());
    };

    return FVCCSimUIHelpers::CreateWell(
        SNew(SWrapBox)
        .UseAllottedSize(true)
        .InnerSlotPadding(FVector2D(6.f, 2.f))

        + SWrapBox::Slot()
        [
            MakeStatItem([this]()
            {
                AFlashPawn* Pawn = SelectionManager.IsValid()
                    ? SelectionManager->GetSelectedFlashPawn().Get() : nullptr;
                return FText::FromString(Pawn ? Pawn->GetActorLabel() : TEXT("No FlashPawn"));
            }, FVCCSimUIHelpers::ColorTextPrimary())
        ]
        + SWrapBox::Slot() [ MakeDot() ]
        + SWrapBox::Slot()
        [
            MakeStatItem([this]()
            {
                if (!SelectionManager.IsValid()) return FText::FromString(TEXT("—"));
                return FText::FromString(FString::Printf(TEXT("%d×%d"),
                    SelectionManager->GetTargetCameraWidth(),
                    SelectionManager->GetTargetCameraHeight()));
            }, FVCCSimUIHelpers::ColorAccent())
        ]
        + SWrapBox::Slot() [ MakeDot() ]
        + SWrapBox::Slot()
        [
            MakeStatItem([this]()
            {
                const int32 ActiveCams = SelectionManager.IsValid()
                    ? SelectionManager->GetActiveCameraCount() : 0;
                return FText::FromString(FString::Printf(TEXT("%d cam%s"),
                    ActiveCams, ActiveCams == 1 ? TEXT("") : TEXT("s")));
            }, FVCCSimUIHelpers::ColorTextSecondary())
        ]
        + SWrapBox::Slot() [ MakeDot() ]
        + SWrapBox::Slot()
        [
            MakeStatItem([this]()
            {
                AFlashPawn* Pawn = SelectionManager.IsValid()
                    ? SelectionManager->GetSelectedFlashPawn().Get() : nullptr;
                const int32 Poses = Pawn ? Pawn->GetPoseCount() : 0;
                return FText::FromString(FString::Printf(TEXT("%d poses"), Poses));
            }, FVCCSimUIHelpers::ColorTextSecondary())
        ]
        + SWrapBox::Slot() [ MakeDot() ]
        + SWrapBox::Slot()
        [
            MakeStatItem([this]()
            {
                const int32 Targets = SelectionManager.IsValid()
                    ? SelectionManager->GetEnabledTargetActorCount() : 0;
                return FText::FromString(FString::Printf(TEXT("%d targets"), Targets));
            }, FVCCSimUIHelpers::ColorTextSecondary())
        ],
        FMargin(8.f, 5.f));
}

TSharedRef<SWidget> SVCCSimPanel::CreateSegmentedNavBar()
{
    return SNew(SBorder)
        .BorderImage(FVCCSimUIHelpers::GetSegmentedTrackBrush())
        .Padding(FMargin(3.f))
        [
            SNew(SHorizontalBox)
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(0.f, 0.f, 2.f, 0.f))
            [
                CreateNavTabButton(0, TEXT("Setup"),
                    TEXT("FlashPawn, camera channels, resolution, target actors & ground overrides"))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(1.f, 0.f, 1.f, 0.f))
            [
                CreateNavTabButton(1, TEXT("Capture"),
                    TEXT("Path generation, pose preview, lighting schedule & dataset capture"))
            ]
            + SHorizontalBox::Slot().FillWidth(1.f).Padding(FMargin(2.f, 0.f, 0.f, 0.f))
            [
                CreateNavTabButton(2, TEXT("Tools"),
                    TEXT("Scene analysis & point cloud visualization"))
            ]
        ];
}

TSharedRef<SWidget> SVCCSimPanel::CreateNavTabButton(int32 TabIdx, const FString& Label, const FString& ToolTip)
{
    return SNew(SButton)
        .ButtonStyle(&FVCCSimUIHelpers::GetChipButtonStyle())
        .ContentPadding(FMargin(0.f))
        .ToolTipText(FText::FromString(ToolTip))
        .OnClicked_Lambda([this, TabIdx]() -> FReply
        {
            ActiveTabIndex = TabIdx;
            return FReply::Handled();
        })
        [
            SNew(SBorder)
            .BorderImage_Lambda([this, TabIdx]() -> const FSlateBrush*
            {
                return (ActiveTabIndex == TabIdx)
                    ? FVCCSimUIHelpers::GetPillAccentBrush()
                    : FAppStyle::GetBrush("NoBrush");
            })
            .Padding(FMargin(6.f, 5.f))
            .HAlign(HAlign_Center)
            .VAlign(VAlign_Center)
            [
                SNew(STextBlock)
                .Text(FText::FromString(Label))
                .Font(FVCCSimUIHelpers::FontButton())
                .Justification(ETextJustify::Center)
                .ColorAndOpacity_Lambda([this, TabIdx]()
                {
                    return FSlateColor(ActiveTabIndex == TabIdx
                        ? FVCCSimUIHelpers::ColorTextPrimary()
                        : FVCCSimUIHelpers::ColorTextSecondary());
                })
            ]
        ];
}

// ============================================================================
// PANEL STATE PERSISTENCE
// ============================================================================

void SVCCSimPanel::SavePanelState()
{
    GatherSubPanelStates();
    FVCCSimConfigManager::Get().SavePanelConfiguration();
}

void SVCCSimPanel::LoadPanelState()
{
    FVCCSimConfigManager::Get().LoadPanelConfiguration();
    UpdateSubPanelsFromState();
}

void SVCCSimPanel::UpdateSubPanelsFromState()
{
    const auto& States = FVCCSimConfigManager::Get().GetPanelStates();
    ActiveTabIndex = FMath::Clamp(States.ActiveTabIndex, 0, 2);

    if (SelectionManager.IsValid())
    {
        SelectionManager->SetGroundActorSectionExpanded(States.bGroundActorSectionExpanded);
        SelectionManager->SetLookAtSectionExpanded(States.bLookAtSectionExpanded);
        SelectionManager->LoadFromConfigManager();
    }
    if (PathImageCaptureManager.IsValid())
    {
        PathImageCaptureManager->SetPathGenSectionExpanded(States.bPathGenSectionExpanded);
        PathImageCaptureManager->SetPosePreviewSectionExpanded(States.bPosePreviewSectionExpanded);
        PathImageCaptureManager->SetLightingScheduleExpanded(States.bLightingScheduleExpanded);
        PathImageCaptureManager->LoadFromConfigManager();
    }
    if (SceneAnalysisManager.IsValid())
    {
        SceneAnalysisManager->SetSceneAnalysisSectionExpanded(States.bSceneAnalysisSectionExpanded);
    }
    if (PointCloudManager.IsValid())
    {
        PointCloudManager->SetPointCloudSectionExpanded(States.bPointCloudSectionExpanded);
    }
}

void SVCCSimPanel::GatherSubPanelStates()
{
    FVCCSimConfigManager::FPanelStates States;
    States.ActiveTabIndex = ActiveTabIndex;

    if (SelectionManager.IsValid())
    {
        States.bGroundActorSectionExpanded = SelectionManager->IsGroundActorSectionExpanded();
        States.bLookAtSectionExpanded = SelectionManager->IsLookAtSectionExpanded();
    }
    if (PathImageCaptureManager.IsValid())
    {
        States.bPathGenSectionExpanded = PathImageCaptureManager->IsPathGenSectionExpanded();
        States.bPosePreviewSectionExpanded = PathImageCaptureManager->IsPosePreviewSectionExpanded();
        States.bLightingScheduleExpanded = PathImageCaptureManager->IsLightingScheduleExpanded();
        PathImageCaptureManager->SaveToConfigManager();
    }
    if (SceneAnalysisManager.IsValid())
    {
        States.bSceneAnalysisSectionExpanded = SceneAnalysisManager->IsSceneAnalysisSectionExpanded();
    }
    if (PointCloudManager.IsValid())
    {
        States.bPointCloudSectionExpanded = PointCloudManager->IsPointCloudSectionExpanded();
    }

    FVCCSimConfigManager::Get().SetPanelStates(States);
}

// ============================================================================
// PANEL FACTORY
// ============================================================================

namespace FVCCSimPanelFactory
{
    const FName TabId = FName("VCCSimPanel");

    void RegisterTabSpawner(FTabManager& TabManager)
    {
        TabManager.RegisterTabSpawner(TabId, FOnSpawnTab::CreateLambda([](const FSpawnTabArgs& Args)
        {
            return SNew(SDockTab)
                .TabRole(ETabRole::PanelTab)
                [
                    SNew(SVCCSimPanel)
                ];
        }))
        .SetDisplayName(NSLOCTEXT("VCCSimEditor", "VCCSimPanelTabTitle", "VCCSim"))
        .SetMenuType(ETabSpawnerMenuType::Hidden)
        .SetIcon(FSlateIcon(FAppStyle::GetAppStyleSetName(), "LevelEditor.Tabs.Viewports"));
    }
}
